// Copyright 2026 The OpenSandbox Authors
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from 'node:fs';
import { inspect } from 'node:util';
import { LlmAdapter, LlmError, resolveRetryPolicy } from '@deepseek-ai/dsh-llm';
import type { GenerateOptions, LlmResolvedModelInfo, StreamChunk } from '@deepseek-ai/dsh-llm';
import { describe, expect, it, vi } from 'vitest';
import { SafeLlmAdapter } from '../src/safe-llm-adapter.js';

const sentinel = 'safe-llm-adapter-secret-sentinel';

class StubAdapter extends LlmAdapter {
  override async resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
    return { provider, id: model, name: model };
  }
  async *stream(_options: GenerateOptions): AsyncIterable<StreamChunk> {
    yield { type: 'finish', reason: { kind: 'stop' } };
  }
}

function diagnosticError(code = sentinel) {
  return Object.assign(new Error(`Bearer ${sentinel}`, { cause: new Error(sentinel) }), {
    code,
    headers: { Authorization: sentinel },
  });
}

describe('SafeLlmAdapter standalone guard', () => {
  it('depends only on @deepseek-ai/dsh-llm with no OpenSandbox or Cordis coupling', () => {
    const source = readFileSync(new URL('../src/safe-llm-adapter.ts', import.meta.url), 'utf8');
    const imports = [...source.matchAll(/^\s*import\s+(?:type\s+)?[\s\S]*?\s+from\s+['"]([^'"]+)['"];?/gm)].map(m => m[1]);
    expect(imports.length).toBeGreaterThan(0);
    expect(imports.every(specifier => specifier === '@deepseek-ai/dsh-llm')).toBe(true);
  });

  it('handles hostile thrown proxies and never invokes error getters during sanitization', async () => {
    const adapter = new StubAdapter();
    const safe = new SafeLlmAdapter(adapter);

    const hostileProxy = new Proxy({}, {
      getPrototypeOf() { throw new Error(`proto ${sentinel}`); },
      getOwnPropertyDescriptor() { throw new Error(`desc ${sentinel}`); },
    });
    vi.spyOn(adapter, 'providerInfo').mockImplementation(() => { throw hostileProxy; });
    let proxyError: unknown;
    try { safe.providerInfo('p'); } catch (error) { proxyError = error; }
    expect(proxyError).toBeInstanceOf(LlmError);
    expect(proxyError).toMatchObject({ code: 'UNKNOWN', stage: 'providerInfo' });
    expect(inspect(proxyError, { depth: 20 })).not.toContain(sentinel);

    let getterCalled = false;
    const getterError = new Error(sentinel);
    Object.defineProperty(getterError, 'failure', {
      get() { getterCalled = true; return { code: 'RATE_LIMIT', message: sentinel }; },
    });
    vi.spyOn(adapter, 'resolveModel').mockRejectedValue(getterError);
    const resolvedError = await safe.resolveModel('p', 'm').catch(error => error);
    expect(getterCalled).toBe(false);
    expect(resolvedError).toBeInstanceOf(LlmError);
    expect(resolvedError).toMatchObject({ code: 'UNKNOWN', stage: 'resolveModel' });
    expect(inspect(resolvedError, { depth: 20 })).not.toContain(sentinel);
  });

  it('preserves offloadImages only for IMAGE_OFFLOAD_REQUIRED and strips diagnostic fields', async () => {
    const adapter = new StubAdapter();
    const safe = new SafeLlmAdapter(adapter);

    vi.spyOn(adapter, 'resolveModel').mockRejectedValueOnce(
      new LlmError(sentinel, 'IMAGE_OFFLOAD_REQUIRED', { status: 413, offloadImages: 3, requestId: sentinel as never }),
    );
    const offloadErr = await safe.resolveModel('p', 'm').catch(error => error);
    expect(offloadErr).toBeInstanceOf(LlmError);
    expect(offloadErr).toMatchObject({ code: 'IMAGE_OFFLOAD_REQUIRED', failure: { status: 413, offloadImages: 3 } });
    expect(offloadErr.failure).not.toHaveProperty('requestId');
    expect(inspect(offloadErr, { depth: 20 })).not.toContain(sentinel);

    vi.spyOn(adapter, 'resolveModel').mockRejectedValueOnce(
      new LlmError(sentinel, 'SERVER', { status: 500, offloadImages: 3 }),
    );
    const serverErr = await safe.resolveModel('p', 'm').catch(error => error);
    expect(serverErr).toMatchObject({ code: 'SERVER', failure: { status: 500 } });
    expect(serverErr.failure).not.toHaveProperty('offloadImages');
  });

  it('maps custom retryable codes deterministically per adapter instance without exposing raw strings', async () => {
    const adapter = new StubAdapter();
    const safe = new SafeLlmAdapter(adapter);
    const rawCode = `provider-secret-${sentinel}`;
    vi.spyOn(adapter, 'providerRetryPolicy').mockReturnValue(
      resolveRetryPolicy({ mode: 'normal', maxRetries: 2, retryableCodes: ['RATE_LIMIT', rawCode] }, 'stub'),
    );

    const firstPolicy = safe.providerRetryPolicy('p');
    const secondPolicy = safe.providerRetryPolicy('p');
    expect(firstPolicy).toEqual(secondPolicy);
    expect(firstPolicy).toMatchObject({ mode: 'normal', retryableCodes: ['RATE_LIMIT', 'ADAPTER_RETRY_1'] });
    expect(JSON.stringify(firstPolicy)).not.toContain(sentinel);

    vi.spyOn(adapter, 'resolveModel').mockRejectedValueOnce(new LlmError(sentinel, rawCode));
    const retryableErr = await safe.resolveModel('p', 'm').catch(error => error);
    expect(retryableErr).toMatchObject({ code: 'ADAPTER_RETRY_1' });

    vi.spyOn(adapter, 'resolveModel').mockRejectedValueOnce(new LlmError(sentinel, 'unconfigured-code'));
    const unconfiguredErr = await safe.resolveModel('p', 'm').catch(error => error);
    expect(unconfiguredErr).toMatchObject({ code: 'ADAPTER_FAILURE' });
  });

  it('sanitizes in-band error and aborted stream finish chunks and clones successful chunks', async () => {
    const adapter = new StubAdapter();
    const safe = new SafeLlmAdapter(adapter);
    const chunk: StreamChunk & { type: 'text-delta' } = { type: 'text-delta', index: 0, text: 'hello' };

    vi.spyOn(adapter, 'stream').mockImplementationOnce(async function* () {
      yield chunk;
      yield {
        type: 'finish',
        reason: { kind: 'error', failure: { code: sentinel, message: sentinel, status: 502, requestId: sentinel as never } },
      };
    });

    const received: StreamChunk[] = [];
    for await (const item of safe.stream({ provider: 'p', model: 'm', messages: [] })) received.push(item);

    expect(received[0]).toEqual({ type: 'text-delta', index: 0, text: 'hello' });
    expect(received[0]).not.toBe(chunk);
    chunk.text = 'mutated';
    expect(received[0]).toEqual({ type: 'text-delta', index: 0, text: 'hello' });

    expect(received[1]).toMatchObject({
      type: 'finish',
      reason: { kind: 'error', failure: { code: 'ADAPTER_FAILURE', status: 502 } },
    });
    expect(JSON.stringify(received[1])).not.toContain(sentinel);
  });

  it('sanitizes sync stream errors and delegates preparedStream failures with stage', async () => {
    const adapter = new StubAdapter();
    const safe = new SafeLlmAdapter(adapter);
    const source = diagnosticError();

    vi.spyOn(adapter, 'stream').mockImplementationOnce(() => { throw source; });
    let syncErr: unknown;
    try { safe.stream({ provider: 'p', model: 'm', messages: [] }); } catch (error) { syncErr = error; }
    expect(syncErr).toBeInstanceOf(LlmError);
    expect(syncErr).toMatchObject({ stage: 'stream', code: 'UNKNOWN' });
    expect(inspect(syncErr, { depth: 20 })).not.toContain(sentinel);

    vi.spyOn(adapter, 'prepareCall').mockResolvedValueOnce({
      model: { provider: 'p', id: 'm', name: 'm' },
      stream: () => { throw source; },
    });
    const prepared = await safe.prepareCall('p', 'm');
    let preparedErr: unknown;
    try { prepared.stream({ provider: 'p', model: 'm', messages: [] }); } catch (error) { preparedErr = error; }
    expect(preparedErr).toBeInstanceOf(LlmError);
    expect(preparedErr).toMatchObject({ stage: 'preparedStream', code: 'UNKNOWN' });
    expect(inspect(preparedErr, { depth: 20 })).not.toContain(sentinel);
  });
});
