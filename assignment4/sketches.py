"""스트리밍 알고리즘 3종 직접 구현: Bloom Filter, Count-Min Sketch, HyperLogLog

- 외부 라이브러리 없이 표준 라이브러리(hashlib, array, math)만 사용
- 해시: BLAKE2b (재현 가능, 프로세스마다 바뀌는 파이썬 내장 hash() 대신 사용)
- 여러 개의 해시 함수가 필요한 Bloom Filter·CMS는 Kirsch-Mitzenmacher 이중 해싱
  g_i(x) = h1(x) + i * h2(x)  (mod 크기) 로 128비트 다이제스트 하나에서 k(또는 d)개 위치를 만든다
"""
import hashlib
import math
from array import array


def hash128(key: bytes, salt: bytes = b""):
    """키 하나에서 64비트 정수 두 개 (h1, h2)를 만든다"""
    d = hashlib.blake2b(key, digest_size=16, salt=salt).digest()
    return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1


def hash64(key: bytes, salt: bytes = b""):
    return int.from_bytes(hashlib.blake2b(key, digest_size=8, salt=salt).digest(), "big")


class BloomFilter:
    """원소 포함 여부 근사 판정. 거짓 양성(FP)은 있지만 거짓 음성(FN)은 없다"""

    def __init__(self, m_bits: int, k: int):
        self.m, self.k, self.n = m_bits, k, 0
        self.bits = bytearray((m_bits + 7) // 8)

    @classmethod
    def for_capacity(cls, n: int, fpr: float):
        """원소 n개를 목표 오탐률 fpr로 담기 위한 최적 크기: m = -n ln p / (ln 2)², k = (m/n) ln 2"""
        m = math.ceil(-n * math.log(fpr) / math.log(2) ** 2)
        return cls(m, max(1, round(m / n * math.log(2))))

    def _positions(self, h1, h2):
        m = self.m
        return [(h1 + i * h2) % m for i in range(self.k)]

    def add_hashed(self, h1, h2):
        bits = self.bits
        for p in self._positions(h1, h2):
            bits[p >> 3] |= 1 << (p & 7)
        self.n += 1

    def contains_hashed(self, h1, h2):
        bits = self.bits
        return all(bits[p >> 3] >> (p & 7) & 1 for p in self._positions(h1, h2))

    def add(self, key: bytes):
        self.add_hashed(*hash128(key))

    def __contains__(self, key: bytes):
        return self.contains_hashed(*hash128(key))

    def theoretical_fpr(self, n=None):
        n = self.n if n is None else n
        return (1 - math.exp(-self.k * n / self.m)) ** self.k

    def nbytes(self):
        return len(self.bits)


class CountMinSketch:
    """항목별 빈도 근사 추정. d행 × w열 카운터, 조회는 d개 칸의 최솟값 (항상 실제 이상)"""

    def __init__(self, width: int, depth: int):
        self.w, self.d, self.N = width, depth, 0
        self.rows = [array("I", bytes(4 * width)) for _ in range(depth)]  # uint32 카운터

    @classmethod
    def for_error(cls, eps: float, delta: float):
        """w = ⌈e/ε⌉, d = ⌈ln(1/δ)⌉ → 확률 1-δ 이상으로 f ≤ f̂ ≤ f + εN"""
        return cls(math.ceil(math.e / eps), math.ceil(math.log(1 / delta)))

    def _cols(self, h1, h2):
        w = self.w
        return [(h1 + i * h2) % w for i in range(self.d)]

    def add_hashed(self, h1, h2, c=1):
        for row, col in zip(self.rows, self._cols(h1, h2)):
            row[col] += c
        self.N += c

    def estimate_hashed(self, h1, h2):
        return min(row[col] for row, col in zip(self.rows, self._cols(h1, h2)))

    def add(self, key: bytes, c=1):
        self.add_hashed(*hash128(key), c)

    def estimate(self, key: bytes):
        return self.estimate_hashed(*hash128(key))

    @property
    def epsilon(self):
        return math.e / self.w

    @property
    def delta(self):
        return math.exp(-self.d)

    def nbytes(self):
        return 4 * self.w * self.d


class HyperLogLog:
    """고유 원소 개수 근사 추정. 해시 앞 b비트 = 레지스터 번호, 나머지 비트의 선행 0 개수 + 1 = ρ"""

    def __init__(self, b: int, salt: bytes = b""):
        self.b, self.m, self.salt = b, 1 << b, salt
        self.reg = bytearray(self.m)
        self.alpha = {16: 0.673, 32: 0.697, 64: 0.709}.get(self.m, 0.7213 / (1 + 1.079 / self.m))

    def add_hashed(self, x: int):
        b = self.b
        j = x >> (64 - b)                       # 앞 b비트 → 레지스터 번호
        rest = x & ((1 << (64 - b)) - 1)        # 나머지 64-b비트
        rho = (64 - b) - rest.bit_length() + 1  # 선행 0 개수 + 1
        if rho > self.reg[j]:
            self.reg[j] = rho                   # M[j] ← max(M[j], ρ)

    def add(self, key: bytes):
        self.add_hashed(hash64(key, self.salt))

    def count(self):
        """E = α_m · m² / Σ 2^(-M[j]), 작은 범위는 선형 카운팅으로 보정"""
        m = self.m
        z = sum(2.0 ** -r for r in self.reg)
        e = self.alpha * m * m / z
        zeros = self.reg.count(0)
        if e <= 2.5 * m and zeros:
            e = m * math.log(m / zeros)
        return e

    def merge(self, other: "HyperLogLog"):
        """같은 b의 스케치 두 개를 레지스터별 max로 합친다 (분산 집계)"""
        assert self.b == other.b and self.salt == other.salt
        self.reg = bytearray(max(a, c) for a, c in zip(self.reg, other.reg))
        return self

    @property
    def standard_error(self):
        return 1.04 / math.sqrt(self.m)

    def nbytes(self):
        return self.m  # 레지스터 1바이트씩 (이론상 6비트면 충분)


if __name__ == "__main__":
    # 간단한 자체 검증
    bf = BloomFilter.for_capacity(1000, 0.01)
    for i in range(1000):
        bf.add(f"k{i}".encode())
    assert all(f"k{i}".encode() in bf for i in range(1000)), "Bloom Filter에 거짓 음성 발생"
    cms = CountMinSketch(200, 4)
    for i in range(100):
        cms.add(b"hot")
    cms.add(b"cold")
    assert cms.estimate(b"hot") >= 100 and cms.estimate(b"cold") >= 1
    hll = HyperLogLog(10)
    for i in range(50000):
        hll.add(str(i).encode())
    assert abs(hll.count() - 50000) / 50000 < 0.1
    print("self-check ok", bf.m, bf.k, round(hll.count()))
