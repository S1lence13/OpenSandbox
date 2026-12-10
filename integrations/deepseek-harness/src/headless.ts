// Copyright 2026 The OpenSandbox Authors
// SPDX-License-Identifier: Apache-2.0

import { Context, Inject } from '@deepseek-ai/cordis';
import type { Plugin } from '@deepseek-ai/cordis';
import LlmRuntime, { createUserMessage } from '@deepseek-ai/dsh-llm';
import type { LlmAdapter } from '@deepseek-ai/dsh-llm';
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session';
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection';
import SystemPrompt from '@deepseek-ai/dsh-system-prompt';
import ToolRuntime from '@deepseek-ai/dsh-tools';
import AgentRegistry from '@deepseek-ai/dsh-agent';
import type { Agent, AgentHandle } from '@deepseek-ai/dsh-agent';
import AgentLoop from '@deepseek-ai/dsh-agent-loop';
import * as ShellEnv from '@deepseek-ai/dsh-shell-env';
import * as ToolBash from '@deepseek-ai/dsh-tool-bash';
import * as ToolFs from '@deepseek-ai/dsh-tool-fs';
import * as FsObservationPolicy from '@deepseek-ai/dsh-fs-observation-policy';
import { BindingClosedError } from './errors.js';
import { RemoteShell } from './shell.js';
import { RemoteFileSystem } from './filesystem.js';
import { SafeLlmAdapter } from './safe-llm-adapter.js';
import type { BindingDescriptor, BoundSandbox } from './types.js';

/** All routing and model configuration is explicit; no default model or host provider is loaded. */
export interface HeadlessSessionOptions {
  /** An already-open, application-preflighted sandbox binding. Ownership remains with the caller. */
  binding: BoundSandbox;
  /** Caller-owned adapter, registered only in this session's private Context. */
  adapter: LlmAdapter;
  provider: string;
  model: string;
}

/** An ephemeral dsh Agent with remote-only shell/filesystem tools and guarded editing. */
export interface HeadlessSession {
  readonly descriptor: BindingDescriptor;
  readonly agent: Agent;
  /** Submit a user message through the public Agent API and await whole-agent quiescence. */
  run(text: string): Promise<void>;
  /** Drain the Agent, stop owned commands, and dispose providers/Context. Never close or kill the binding. */
  dispose(): Promise<void>;
}

function requireServices(ctx: Context, services: readonly string[]): void {
  for (const service of services) {
    if (ctx.get(service) === undefined) throw new Error(`Headless composition: required service "${service}" is missing.`);
  }
}

/**
 * Compose one private root Context per live binding. The public kernel allowlist deliberately
 * excludes stock headless/base launchers, host subprocess/filesystem search, PTC and jobs.
 * The binding's caller explicitly chooses close/kill after disposing this session.
 */
export async function createHeadlessSession(options: HeadlessSessionOptions): Promise<HeadlessSession> {
  const { binding, adapter, provider, model } = options;
  if (binding.state !== 'open') throw new BindingClosedError(binding.descriptor.sandboxId);
  if (typeof provider !== 'string' || !provider.trim() || typeof model !== 'string' || !model.trim()) {
    throw new Error('Headless composition requires explicit non-empty provider and model names.');
  }
  const descriptor = Object.freeze({ ...binding.descriptor });
  const ctx = new Context();
  let handle: AgentHandle | undefined, shell: RemoteShell | undefined, fs: RemoteFileSystem | undefined;
  let disposed = false, disposing: Promise<void> | undefined;
  const dispose = (): Promise<void> => {
    if (disposing) return disposing;
    disposed = true;
    disposing = (async () => {
      const failures: unknown[] = [];
      // Keep services available while the Agent's active tool calls unwind. Explicit provider
      // joins precede Context teardown, whose effect disposers are idempotent second passes.
      for (const cleanup of [() => handle?.dispose(), () => shell?.dispose(), () => fs?.dispose(), () => ctx.fiber.dispose()]) {
        try { await cleanup(); } catch (error) { failures.push(error); }
      }
      if (failures.length) throw new AggregateError(failures, 'Headless session disposal failed.');
    })();
    return disposing;
  };
  const mount = async (plugin: Plugin, config?: unknown, service?: string): Promise<void> => {
    requireServices(ctx, Object.keys(Inject.resolve(plugin.inject)));
    await ctx.plugin(plugin, config);
    if (service) requireServices(ctx, [service]);
  };
  try {
    await mount(LlmRuntime, undefined, 'llm');
    await mount(SessionStore, undefined, 'sessions');
    await mount(SessionProjectionRegistry, undefined, 'sessionProjections');
    await mount(SystemPrompt, undefined, 'systemPrompt');
    await mount(ToolRuntime, undefined, 'tools');
    await mount(AgentRegistry, undefined, 'agents');
    await mount(AgentLoop, { agents: [] }, 'agentLoop');
    ctx.llm.registerAdapter([provider], adapter instanceof SafeLlmAdapter ? adapter : new SafeLlmAdapter(adapter));
    await mount(RemoteShell, { binding }, 'shell'); shell = ctx.shell as RemoteShell;
    await mount(RemoteFileSystem, { binding }, 'fs'); fs = ctx.fs as RemoteFileSystem;
    await fs.ready();
    await mount(ShellEnv, { dshHome: descriptor.remoteCwd }, 'shellEnv');
    await mount(ToolBash, { enableRunInBackground: false, promoteOnTimeout: false });
    await mount(ToolFs, {});
    await mount(FsObservationPolicy);
    requireServices(ctx, ['llm', 'sessions', 'sessionProjections', 'systemPrompt', 'tools', 'agents', 'agentLoop', 'shell', 'fs', 'shellEnv']);
    handle = await ctx.agents.create({ sessionId: SessionId(descriptor.sessionId), meta: { cwd: descriptor.remoteCwd }, agentOptions: { provider, model } });
    const agent = handle.agent;
    return Object.freeze({
      descriptor, agent,
      run: async (text: string): Promise<void> => {
        if (disposed) throw new Error('Headless session is disposed.');
        if (typeof text !== 'string') throw new TypeError('Headless session input must be text.');
        agent.followup(createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } }));
        await agent.whenIdle();
      },
      dispose,
    });
  } catch (error) {
    try { await dispose(); } catch (cleanupError) { throw new AggregateError([error, cleanupError], 'Headless composition failed and cleanup was incomplete.'); }
    throw error;
  }
}
