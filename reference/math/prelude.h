// The few helpers of V8 that its math functions use.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#define V8_WARN_UNUSED_RESULT
#define V8_INLINE inline
#define V8_BASE_EXPORT

namespace v8::base {
template <class T, class S>
T bit_cast(S const& s) {
  T t;
  memcpy(&t, &s, sizeof t);
  return t;
}
template <class T>
T Divide(T a, T b) {
  return a / b;
}
template <class T>
T AddWithWraparound(T a, T b) {
  return static_cast<T>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b));
}
template <class T>
T SubWithWraparound(T a, T b) {
  return static_cast<T>(static_cast<uint32_t>(a) - static_cast<uint32_t>(b));
}
template <class T>
T MulWithWraparound(T a, T b) {
  return static_cast<T>(static_cast<uint32_t>(a) * static_cast<uint32_t>(b));
}
template <class T>
T NegateWithWraparound(T a) {
  return static_cast<T>(0u - static_cast<uint32_t>(a));
}
template <class T>
T ShlWithWraparound(T a, int b) {
  return static_cast<T>(static_cast<uint32_t>(a) << (b & 31));
}
}  // namespace v8::base
