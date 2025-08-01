#include "stdint.h"
#include "stdio.h"
#include "fp_inverter.h"

// fp16 데이터는 16비트 부동소수점 형식을 의미하지만,
// C에서는 native 지원하지 않으므로, 16비트 정수형으로 저장합니다.

/**
 * @brief 32비트 float (fp32)를 16비트 half precision (fp16)으로 변환하는 함수
 *
 * IEEE-754 변환을 수행하며, NaN, Infinity, 정규화 및 비정규화(denormal) 케이스를 간단히 처리합니다.
 * 단, 본 예제에서는 반올림(rounding)은 고려하지 않고, 단순히 하위 비트를 잘라냅니다.
 *
 * @param f   변환할 32비트 float 값
 * @return fp16   변환된 16비트 half precision의 bit pattern (uint16_t)
 */
fp16 float_to_fp16(float f)
{
    // float의 bit 패턴에 접근하기 위한 union
    union {
        float f;
        uint32_t u;
    } fconv;
    fconv.f = f;
    uint32_t fbits = fconv.u;

    // fp32의 부호, 지수, 가수 추출
    uint32_t sign = (fbits >> 31) & 0x1;
    int32_t exp = ((fbits >> 23) & 0xFF) - 127;  // fp32의 unbiased exponent
    uint32_t frac = fbits & 0x7FFFFF;              // 23비트 가수

    uint16_t h;

    // 특수 케이스: NaN 및 Infinity
    if ((fbits & 0x7F800000) == 0x7F800000) {
        if (frac != 0) {
            // NaN인 경우: fp16에서 지수는 모두 1로, 일부 가수 비트를 보존
            h = (uint16_t)((sign << 15) | (0x1F << 10) | (frac >> 13));
        } else {
            // Infinity
            h = (uint16_t)((sign << 15) | (0x1F << 10));
        }
        return h;
    }

    // 정규 범위 내의 값들
    if (exp > 15) {
        // fp16의 정규화 범위를 초과하면 Infinity로 처리
        h = (uint16_t)((sign << 15) | (0x1F << 10));
        return h;
    }

    if (exp < -14) {
        // 비정규화(subnormal) 또는 underflow 처리
        if (exp < -24) {
            // 너무 작은 값은 0으로 처리 (signed zero)
            h = (uint16_t)(sign << 15);
            return h;
        }
        // 비정규화 fp16: 정규화 시 implicit 1을 가수에 포함하여 오른쪽으로 shift
        int shift = (-14 - exp);
        uint32_t subnorm = (frac | 0x00800000) >> (shift + 1);
        h = (uint16_t)((sign << 15) | subnorm);
        return h;
    }

    // 일반적인 정규화 케이스
    uint16_t new_exp = (uint16_t)(exp + 15);    // fp16의 bias는 15
    uint16_t new_frac = (uint16_t)(frac >> 13);   // 23비트 가수를 10비트로 줄임
    h = (uint16_t)((sign << 15) | (new_exp << 10) | new_frac);
    return h;
}

/**
 * @brief fp16 (16비트 부동소수점, IEEE-754 half precision)의 bit pattern을
 *        float (fp32, IEEE-754 단정밀도) 값으로 변환하는 함수.
 *
 * @param h  fp16 값 (비트 패턴)
 * @return float  변환된 단정밀도 부동소수점 값
 */
float fp16_to_float(fp16 h)
{
    // fp16 구성: 1비트 부호, 5비트 지수, 10비트 가수
    uint16_t h_exp = h & 0x7C00;      // 지수 부분 (5비트: bit 10~14)
    uint16_t h_sig = h & 0x03FF;      // 가수 부분 (10비트: bit 0~9)
    uint32_t f_sgn = ((uint32_t)h & 0x8000) << 16; // 부호 비트를 32비트 위치로 이동

    uint32_t f_exp, f_sig;
    if (h_exp == 0) {
        // 지수가 0인 경우: 0 또는 subnormal(비정규화) 숫자
        if (h_sig == 0) {
            // ±0인 경우
            f_exp = 0;
            f_sig = 0;
        } else {
            // 비정규화 숫자: 가수를 정규화하여 fp32의 지수, 가수로 변환
            int shift = 0;
            while ((h_sig & 0x0400) == 0) { // 0x0400: 가수의 최고 비트 (bit10)
                h_sig <<= 1;
                shift++;
            }
            // 정규화 과정에서 숨겨진 1(bit10) 제거
            h_sig &= 0x03FF;
            // fp16의 subnormal은 실제 지수가 -14 (즉, 1-15)입니다.
            // fp32의 bias는 127이므로, 변환 후 지수는 (127 - 14 - shift)가 됩니다.
            f_exp = (127 - 14 - shift) << 23;
            f_sig = ((uint32_t)h_sig) << 13;
        }
    } else if (h_exp == 0x7C00) {
        // 지수가 모두 1인 경우: Infinity 또는 NaN
        f_exp = 0xFF << 23;
        f_sig = ((uint32_t)h_sig) << 13;
    } else {
        // 정규화된 숫자: fp16 지수는 bias 15, fp32 지수는 bias 127이므로 변환
        uint32_t exp = (h >> 10) & 0x1F;  // fp16의 실제 지수 (biased 상태)
        f_exp = (exp - 15 + 127) << 23;
        f_sig = ((uint32_t)h_sig) << 13;
    }

    // fp32의 bit 패턴 구성: 부호 | 지수 | 가수
    uint32_t f_bits = f_sgn | f_exp | f_sig;
    union {
        uint32_t u;
        float f;
    } conv;
    conv.u = f_bits;
    return conv.f;
}

// bfloat16은 16비트로 표현되며, float의 상위 16비트를 그대로 사용합니다.

/**
 * @brief 32비트 float (fp32)를 bfloat16으로 변환하는 함수
 *
 * float의 32비트 bit 패턴에서 상위 16비트를 취하여 bfloat16 값으로 변환합니다.
 * (필요에 따라 rounding을 적용할 수 있으나, 여기서는 단순 truncation 방식을 사용합니다.)
 *
 * @param f   변환할 32비트 float 값
 * @return bfloat16   변환된 bfloat16의 bit pattern (uint16_t)
 */
bf16 float_to_bf16(float f)
{
    union {
        float f;
        uint32_t u;
    } v;
    v.f = f;

    // 간단히 상위 16비트를 취합니다.
    // (정밀도를 높이기 위해 rounding 처리를 하고 싶다면, 하위 16비트의 값에 따라 보정할 수 있습니다.)
    bf16 bf = (bf16)(v.u >> 16);
    return bf;
}

/**
 * @brief bfloat16의 bit pattern을 float (fp32) 값으로 변환하는 함수.
 *
 * bfloat16 값은 float의 상위 16비트에 해당하므로, 이를 32비트 float의 상위 16비트로 위치시키고,
 * 하위 16비트는 0으로 채워서 float 값을 복원합니다.
 *
 * @param b  bfloat16 값 (비트 패턴)
 * @return float  변환된 32비트 부동소수점 값
 */
float bf16_to_float(bf16 b)
{
    union {
        float f;
        uint32_t u;
    } v;
    // bfloat16 값이 float의 상위 16비트에 위치하도록 좌측 이동
    v.u = ((uint32_t)b) << 16;
    return v.f;
}
