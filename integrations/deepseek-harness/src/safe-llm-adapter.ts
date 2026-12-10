// Copyright 2026 The OpenSandbox Authors
// SPDX-License-Identifier: Apache-2.0

import { HarnessError, LlmAdapter, LlmError } from '@deepseek-ai/dsh-llm';
import type { GenerateOptions, LlmErrorOptions, PreparedAdapterCall, StreamChunk } from '@deepseek-ai/dsh-llm';

type AdapterStage = 'providerInfo' | 'providerRetryPolicy' | 'imageRequestPricing' | 'priceImages' |
  'listModels' | 'resolveModel' | 'prepareCall' | 'stream' | 'preparedStream';

const SAFE_LLM_CODES = new Set([
  'UNKNOWN', 'ABORTED', 'AUTH', 'MISSING_CREDENTIAL', 'INVALID_CREDENTIAL', 'RATE_LIMIT', 'SERVER',
  'TIMEOUT', 'TRANSPORT', 'EMPTY_RESPONSE', 'CONTEXT_WINDOW_EXCEEDED', 'QUOTA', 'ACCOUNT_QUOTA',
  'IMAGE_OFFLOAD_REQUIRED', 'NO_ADAPTER', 'INVALID_CONFIG', 'UNKNOWN_MODEL', 'UNSUPPORTED_OPTION',
  'UNSUPPORTED_CONTENT', 'UNSUPPORTED_REASONING_EFFORT',
]);

/** Read only data properties. An SDK's diagnostic getter/proxy must never run during sanitization. */
function dataValue(value: unknown, key: string): unknown {
  if ((typeof value !== 'object' || value === null) && typeof value !== 'function') return undefined;
  try {
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    return descriptor && 'value' in descriptor ? descriptor.value : undefined;
  } catch { return undefined; }
}

/** Preserve the adapter SPI while keeping its failure objects outside dsh's diagnostic surfaces. */
export class SafeLlmAdapter extends LlmAdapter {
  readonly #adapter: LlmAdapter;
  readonly #retryCodes = new Map<string, string>();
  constructor(adapter: LlmAdapter) { super(); this.#adapter = adapter; }
  #code(code: unknown): string {
    if (typeof code !== 'string') return 'UNKNOWN';
    if (SAFE_LLM_CODES.has(code)) return code;
    return this.#retryCodes.get(code) ?? 'ADAPTER_FAILURE';
  }
  #failure(stage: AdapterStage, value: unknown, inBand = false): LlmError {
    let typed = false, regularError = false;
    try { typed = value instanceof HarnessError; regularError = value instanceof Error; } catch { /* Hostile thrown proxies are unknown failures. */ }
    const facts = inBand ? value : dataValue(value, 'failure');
    const carriedCode = dataValue(facts, 'code'), message = dataValue(facts, 'message'), requestId = dataValue(facts, 'requestId');
    const status = dataValue(facts, 'status'), delay = dataValue(facts, 'providerRetryAfterMs'), images = dataValue(facts, 'offloadImages');
    // The published runtime also recognizes validated neutral failure records carried by ordinary
    // Error objects. Preserve that routing behavior without carrying their diagnostic strings.
    const validFacts = typeof carriedCode === 'string' && carriedCode.length > 0 && typeof message === 'string' && message.length > 0 &&
      (status === undefined || typeof status === 'number' && Number.isInteger(status) && status >= 100 && status <= 599) &&
      (delay === undefined || typeof delay === 'number' && Number.isFinite(delay) && delay > 0) &&
      (images === undefined || typeof images === 'number' && Number.isSafeInteger(images) && images > 0) &&
      (requestId === undefined || typeof requestId === 'string' && requestId.length > 0);
    const ownCode = dataValue(value, 'code');
    let classification: unknown;
    if (inBand) classification = validFacts ? carriedCode : undefined;
    else if (typed || regularError && validFacts && ownCode === carriedCode) classification = ownCode;
    const code = this.#code(classification);
    const options: LlmErrorOptions = {
      ...(typeof status === 'number' && Number.isInteger(status) && status >= 100 && status <= 599 ? { status } : {}),
      ...(typeof delay === 'number' && Number.isFinite(delay) && delay > 0 ? { providerRetryAfterMs: delay } : {}),
      ...(code === 'IMAGE_OFFLOAD_REQUIRED' && typeof images === 'number' && Number.isSafeInteger(images) && images > 0 ? { offloadImages: images } : {}),
    };
    // Only static text/classification and checked numeric facts survive. Never retain the original
    // exception, message, stack, request id, cause, headers, body or arbitrary diagnostic fields.
    return Object.assign(new LlmError(`LLM adapter ${stage} failed.`, code, options), { stage });
  }
  #sync<T>(stage: AdapterStage, operation: () => T): T {
    try { return operation(); } catch (error) { throw this.#failure(stage, error); }
  }
  async #async<T>(stage: AdapterStage, operation: () => T | PromiseLike<T>): Promise<T> {
    try { return await operation(); } catch (error) { throw this.#failure(stage, error); }
  }
  override providerInfo(...args: Parameters<LlmAdapter['providerInfo']>): ReturnType<LlmAdapter['providerInfo']> {
    return this.#sync('providerInfo', () => structuredClone(this.#adapter.providerInfo(...args)));
  }
  override providerRetryPolicy(...args: Parameters<LlmAdapter['providerRetryPolicy']>): ReturnType<LlmAdapter['providerRetryPolicy']> {
    return this.#sync('providerRetryPolicy', () => {
      const policy = structuredClone(this.#adapter.providerRetryPolicy(...args));
      if (policy?.mode !== 'normal') return policy;
      // Custom provider codes are opaque strings, potentially diagnostic data. Map only configured
      // codes to safe session-local identities and apply the same mapping to failures, preserving
      // retry eligibility without publishing those strings or making unrelated unknown errors retryable.
      return { ...policy, retryableCodes: policy.retryableCodes.map(code => {
        if (SAFE_LLM_CODES.has(code)) return code;
        let safe = this.#retryCodes.get(code);
        if (!safe) { safe = `ADAPTER_RETRY_${this.#retryCodes.size + 1}`; this.#retryCodes.set(code, safe); }
        return safe;
      }) };
    });
  }
  override imageRequestPricing(...args: Parameters<LlmAdapter['imageRequestPricing']>): ReturnType<LlmAdapter['imageRequestPricing']> {
    return this.#sync('imageRequestPricing', () => {
      const pricing = this.#adapter.imageRequestPricing(...args);
      if (!pricing) return pricing;
      const priceImages = pricing.priceImages;
      return { priceImages: images => this.#sync('priceImages', () => structuredClone(priceImages.call(pricing, images))) };
    });
  }
  override listModels(...args: Parameters<LlmAdapter['listModels']>): ReturnType<LlmAdapter['listModels']> {
    return this.#async('listModels', async () => structuredClone(await this.#adapter.listModels(...args)));
  }
  override resolveModel(...args: Parameters<LlmAdapter['resolveModel']>): ReturnType<LlmAdapter['resolveModel']> {
    return this.#async('resolveModel', async () => structuredClone(await this.#adapter.resolveModel(...args)));
  }
  override prepareCall(...args: Parameters<LlmAdapter['prepareCall']>): ReturnType<LlmAdapter['prepareCall']> {
    return this.#async('prepareCall', async (): Promise<PreparedAdapterCall> => {
      const prepared = await this.#adapter.prepareCall(...args);
      const model = structuredClone(prepared.model), dispatch = prepared.stream;
      return { model, stream: options => this.#stream(this.#sync('preparedStream', () => dispatch.call(prepared, options)), 'preparedStream') };
    });
  }
  override stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    return this.#stream(this.#sync('stream', () => this.#adapter.stream(options)), 'stream');
  }
  async *#stream(source: AsyncIterable<StreamChunk>, stage: AdapterStage): AsyncIterable<StreamChunk> {
    try {
      for await (const produced of source) {
        // Materialize data before it leaves this guard: consumers must never trigger a lazy
        // adapter getter/proxy later. Callable SPI items are delegated separately, not cloned.
        const chunk = structuredClone(produced);
        if (chunk.type === 'finish' && (chunk.reason.kind === 'error' || chunk.reason.kind === 'aborted')) {
          yield { type: 'finish', reason: { kind: chunk.reason.kind, failure: this.#failure(stage, chunk.reason.failure, true).failure } };
        } else yield chunk;
      }
    } catch (error) { throw this.#failure(stage, error); }
  }
}
