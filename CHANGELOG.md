# Changelog

## 0.1.2

- Invalidate affected caches when field copies or broadcasts fail after partial
  writes, while preserving the original exception and existing storage.
- Copy whole-object validity flags only after data copy succeeds; failed copies
  leave derived fields invalid so they can be recomputed from the stored inputs.

## 0.1.1

- Fix `@reactive` recomputation code generation for calls with keyword
  arguments, including keyword splats, keyword-only calls and `do` blocks.
