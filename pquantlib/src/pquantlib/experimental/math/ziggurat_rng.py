"""Ziggurat-algorithm standard-normal random-number generator.

# C++ parity: ql/experimental/math/zigguratrng.{hpp,cpp} (v1.42.1)
# (Copyright 2010 Kakhkhor Abdijalilov).

Returns standard normal variates via the Ziggurat method of Marsaglia
and Tsang (2000), "The Ziggurat Method for Generating Random
Variables", *Journal of Statistical Software* 5 (8). The underlying
uniform source is the 32-bit MT19937 (``MersenneTwisterUniformRng``).

The C++ implementation deliberately avoids the step-1/step-2
correlation of the original paper by consuming only the leftmost 24
bits of each 32-bit MT word (1 bit for the tail sign, 7 bits for the
strip index, 24 bits for accept/reject). The Python port reproduces
this bit-layout exactly so that — because the MT uniform stream and the
``InverseCumulativeNormal`` tail quantile are already bit-identical to
C++ — the emitted standard-normal stream is bit-identical to the C++
``ZigguratRng`` for any nonzero seed.

The tabulated constants ``_F`` (strip exp values), ``_K`` (acceptance
thresholds ``2^24 x[i]/x[i+1]``) and ``_W`` (``2^-24 x[i]``) are
transcribed verbatim from ``zigguratrng.cpp``.
"""

from __future__ import annotations

from typing import ClassVar

from pquantlib.math import ieee
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.math.randomnumbers.random_number_generator import Sample
from pquantlib.math.randomnumbers.random_sequence_generator import RandomSequenceGenerator

# Tail probability (base-strip tail). C++ zigguratrng.cpp:36-37.
_P: float = 2.880541027242713e-004
_Q: float = 1.0 - _P

# values of exp(-0.5*x*x). C++ ``f_``.
_F = (
    1.000000000000000e000, 9.635996931557717e-001,
    9.362826817083744e-001, 9.130436479920410e-001,
    8.922816508023054e-001, 8.732430489268560e-001,
    8.555006078850665e-001, 8.387836053106493e-001,
    8.229072113952640e-001, 8.077382946961230e-001,
    7.931770117838610e-001, 7.791460859417049e-001,
    7.655841739092376e-001, 7.524415591857053e-001,
    7.396772436833397e-001, 7.272569183545073e-001,
    7.151515074204785e-001, 7.033360990258188e-001,
    6.917891434460373e-001, 6.804918410064157e-001,
    6.694276673577075e-001, 6.585820000586550e-001,
    6.479418211185520e-001, 6.374954773431460e-001,
    6.272324852578157e-001, 6.171433708265636e-001,
    6.072195366326060e-001, 5.974531509518134e-001,
    5.878370544418217e-001, 5.783646811267034e-001,
    5.690299910747226e-001, 5.598274127106959e-001,
    5.507517931210564e-001, 5.417983550317252e-001,
    5.329626593899887e-001, 5.242405726789938e-001,
    5.156282382498731e-001, 5.071220510813057e-001,
    4.987186354765854e-001, 4.904148252893227e-001,
    4.822076463348397e-001, 4.740943006982505e-001,
    4.660721526945719e-001, 4.581387162728729e-001,
    4.502916436869279e-001, 4.425287152802475e-001,
    4.348478302546628e-001, 4.272469983095633e-001,
    4.197243320540391e-001, 4.122780401070255e-001,
    4.049064208114891e-001, 3.976078564980433e-001,
    3.903808082413902e-001, 3.832238110598844e-001,
    3.761354695144552e-001, 3.691144536682758e-001,
    3.621594953730338e-001, 3.552693848515477e-001,
    3.484429675498729e-001, 3.416791412350141e-001,
    3.349768533169716e-001, 3.283350983761528e-001,
    3.217529158792090e-001, 3.152293880681579e-001,
    3.087636380092523e-001, 3.023548277894802e-001,
    2.960021568498564e-001, 2.897048604458110e-001,
    2.834622082260129e-001, 2.772735029218981e-001,
    2.711380791410257e-001, 2.650553022581624e-001,
    2.590245673987112e-001, 2.530452985097663e-001,
    2.471169475146971e-001, 2.412389935477517e-001,
    2.354109422657280e-001, 2.296323252343031e-001,
    2.239026993871343e-001, 2.182216465563709e-001,
    2.125887730737364e-001, 2.070037094418741e-001,
    2.014661100762035e-001, 1.959756531181106e-001,
    1.905320403209139e-001, 1.851349970107136e-001,
    1.797842721249623e-001, 1.744796383324025e-001,
    1.692208922389250e-001, 1.640078546849280e-001,
    1.588403711409353e-001, 1.537183122095867e-001,
    1.486415742436971e-001, 1.436100800919331e-001,
    1.386237799858510e-001, 1.336826525846477e-001,
    1.287867061971040e-001, 1.239359802039816e-001,
    1.191305467087186e-001, 1.143705124498883e-001,
    1.096560210158178e-001, 1.049872554103546e-001,
    1.003644410295456e-001, 9.578784912257826e-002,
    9.125780082763474e-002, 8.677467189554304e-002,
    8.233889824295743e-002, 7.795098251465470e-002,
    7.361150188475492e-002, 6.932111739418027e-002,
    6.508058521363191e-002, 6.089077034856640e-002,
    5.675266348153862e-002, 5.266740190350321e-002,
    4.863629586028410e-002, 4.466086220087247e-002,
    4.074286807479065e-002, 3.688438878696881e-002,
    3.308788614650520e-002, 2.935631744025387e-002,
    2.569329193614964e-002, 2.210330461611161e-002,
    1.859210273716583e-002, 1.516729801067205e-002,
    1.183947865798232e-002, 8.624484412930473e-003,
    5.548995220816476e-003, 2.669629083902507e-003,
)

# acceptance thresholds 2^24*x[i]/x[i+1]. _K[0] is special. C++ ``k_``.
_K = (
    15555141, 0,
    12590647, 14272656,
    14988942, 15384587,
    15635012, 15807564,
    15933580, 16029597,
    16105158, 16166150,
    16216402, 16258511,
    16294298, 16325081,
    16351834, 16375294,
    16396029, 16414482,
    16431005, 16445883,
    16459346, 16471581,
    16482747, 16492974,
    16502372, 16511034,
    16519042, 16526462,
    16533356, 16539772,
    16545758, 16551351,
    16556587, 16561496,
    16566104, 16570437,
    16574515, 16578357,
    16581980, 16585401,
    16588633, 16591688,
    16594579, 16597314,
    16599905, 16602358,
    16604682, 16606885,
    16608972, 16610949,
    16612822, 16614597,
    16616276, 16617865,
    16619367, 16620786,
    16622125, 16623387,
    16624575, 16625690,
    16626735, 16627713,
    16628624, 16629470,
    16630253, 16630974,
    16631634, 16632233,
    16632773, 16633254,
    16633677, 16634041,
    16634346, 16634593,
    16634781, 16634910,
    16634979, 16634987,
    16634934, 16634817,
    16634637, 16634390,
    16634075, 16633689,
    16633231, 16632698,
    16632085, 16631390,
    16630609, 16629737,
    16628768, 16627698,
    16626520, 16625226,
    16623808, 16622257,
    16620563, 16618714,
    16616696, 16614494,
    16612091, 16609465,
    16606593, 16603449,
    16599999, 16596206,
    16592025, 16587402,
    16582273, 16576559,
    16570163, 16562965,
    16554812, 16545511,
    16534809, 16522368,
    16507733, 16490265,
    16469045, 16442690,
    16409026, 16364394,
    16302111, 16208408,
    16049219, 15707338,
)

# values of 2^{-24}*x[i]. _W[0] is special. C++ ``w_``.
_W = (
    2.213171867573477e-007, 1.623158840564778e-008,
    2.162882274558596e-008, 2.542424120326624e-008,
    2.845751269184242e-008, 3.103351823837397e-008,
    3.330064883086164e-008, 3.534334554922425e-008,
    3.721467240506913e-008, 3.895036212891571e-008,
    4.057573787247544e-008, 4.210946627340346e-008,
    4.356574479471913e-008, 4.495565083232566e-008,
    4.628801273561392e-008, 4.756999377168848e-008,
    4.880749623079987e-008, 5.000544871575862e-008,
    5.116801519263080e-008, 5.229875022755345e-008,
    5.340071633852936e-008, 5.447657412343023e-008,
    5.552865246542405e-008, 5.655900391923845e-008,
    5.756944891143612e-008, 5.856161138431779e-008,
    5.953694781545649e-008, 6.049677105184184e-008,
    6.144227004387700e-008, 6.237452630714050e-008,
    6.329452775023089e-008, 6.420318036567782e-008,
    6.510131817439508e-008, 6.598971173307500e-008,
    6.686907545162751e-008, 6.774007391947947e-008,
    6.860332740181531e-008, 6.945941663712532e-008,
    7.030888704386109e-008, 7.115225242518010e-008,
    7.198999824564194e-008, 7.282258454149729e-008,
    7.365044851627824e-008, 7.447400686528278e-008,
    7.529365786588351e-008, 7.610978326509584e-008,
    7.692274999129007e-008, 7.773291171314836e-008,
    7.854061026581177e-008, 7.934617696152180e-008,
    8.014993379984568e-008, 8.095219459071287e-008,
    8.175326600192373e-008, 8.255344854147119e-008,
    8.335303748390705e-008, 8.415232374905104e-008,
    8.495159474056128e-008, 8.575113515123489e-008,
    8.655122774137352e-008, 8.735215409611426e-008,
    8.815419536728245e-008, 8.895763300505963e-008,
    8.976274948457178e-008, 9.056982903238356e-008,
    9.137915835783214e-008, 9.219102739414587e-008,
    9.300573005436895e-008, 9.382356500725440e-008,
    9.464483647849558e-008, 9.546985508294559e-008,
    9.629893869382930e-008, 9.713241335539087e-008,
    9.797061424595009e-008, 9.881388669897357e-008,
    9.966258729051657e-008, 1.005170850022725e-007,
    1.013777624705017e-007, 1.022450173323223e-007,
    1.031192636822607e-007, 1.040009336536155e-007,
    1.048904791411299e-007, 1.057883736837368e-007,
    1.066951145288121e-007, 1.076112249025135e-007,
    1.085372565144899e-007, 1.094737923296323e-007,
    1.104214496447496e-007, 1.113808835142578e-007,
    1.123527905763905e-007, 1.133379133403490e-007,
    1.143370450055439e-007, 1.153510348970830e-007,
    1.163807946174674e-007, 1.174273050337859e-007,
    1.184916242434419e-007, 1.195748966907839e-007,
    1.206783636434635e-007, 1.218033752829236e-007,
    1.229514047207811e-007, 1.241240643255547e-007,
    1.253231248369812e-007, 1.265505378645533e-007,
    1.278084625218070e-007, 1.290992971506620e-007,
    1.304257173581136e-007, 1.317907219454484e-007,
    1.331976887933646e-007, 1.346504434266883e-007,
    1.361533438964878e-007, 1.377113869008423e-007,
    1.393303418955523e-007, 1.410169225999109e-007,
    1.427790092234294e-007, 1.446259406525023e-007,
    1.465689049606532e-007, 1.486214710528821e-007,
    1.508003278008381e-007, 1.531263366890930e-007,
    1.556260733859904e-007, 1.583341605221148e-007,
    1.612969382476045e-007, 1.645785196056458e-007,
    1.682713836756925e-007, 1.725163463961286e-007,
    1.775441320326934e-007, 1.837747608550914e-007,
    1.921108355867039e-007, 2.051961336074264e-007,
)

# C++ ``c[2] = {-1, 1}`` sign table.
_C = (-1, 1)


class ZigguratRng:
    """Standard-normal RNG via the Ziggurat method.

    # C++ parity: ``class ZigguratRng`` in
    # ql/experimental/math/zigguratrng.hpp:52-60 (v1.42.1).

    The MT19937 uniform source is bit-identical to C++; combined with
    the verbatim ziggurat tables and the same 24-bit accept/reject
    layout, the standard-normal stream matches C++ bit-for-bit. A
    nonzero seed is required (the C++ default-0 ``SeedGenerator`` clock
    fallback is not ported — see ``MersenneTwisterUniformRng``).
    """

    __slots__ = ("_mt32",)

    def __init__(self, seed: int) -> None:
        # C++ default seed is 0 -> SeedGenerator; the ported MT refuses
        # seed 0 explicitly (clock fallback not ported).
        self._mt32: MersenneTwisterUniformRng = MersenneTwisterUniformRng(seed)

    def _next_gaussian(self) -> float:
        # C++ parity: ``ZigguratRng::nextGaussian`` zigguratrng.cpp:241-271.
        while True:
            j = self._mt32.next_int32()  # 32 bits of randomness
            f = j & 1  # 1 bit to choose a tail sign
            j >>= 1
            i = j & 0x7F  # 7 bits to choose a strip
            j >>= 7  # the last 24 bits for acceptance/rejection
            # x is uniform within the i-th strip.
            x = (_C[f] * j) * _W[i]
            if j < _K[i]:  # accept x
                return x

            # handle rejections
            if i != 0:  # upper strips
                if (_F[i - 1] - _F[i]) * self._mt32.next_real() + _F[i] < ieee.exp(
                    -0.5 * x * x
                ):
                    return x
            else:  # base strip, sample from the tail
                return _C[f] * InverseCumulativeNormal.standard_value(
                    _P * self._mt32.next_real() + _Q
                )

    def next(self) -> Sample:
        """Return one standard-normal sample with weight 1.0.

        # C++ parity: ``ZigguratRng::next`` zigguratrng.hpp:55.
        """
        return Sample(value=self._next_gaussian(), weight=1.0)

    def dimension(self) -> int:
        """Scalar RNG — dimension is always 1."""
        return 1


class Ziggurat:
    """RNG traits for the Ziggurat generator.

    # C++ parity: ``struct Ziggurat`` in
    # ql/experimental/math/zigguratrng.hpp:63-74 (v1.43).

    A C++ traits struct — no instance is ever created — but not an empty tag
    type: it names the generator types a Monte Carlo engine will get, carries
    the compile-time ``allowsErrorEstimate`` flag that those engines branch
    on, and provides the sequence-generator factory. It is the same shape as
    :class:`~pquantlib.math.randomnumbers.rng_traits.PseudoRandom` and is
    ported the same way — the C++ typedefs become class attributes holding the
    classes themselves, which is enough for the same job.

    Unlike ``PseudoRandom`` there is no inverse-cumulative stage: the Ziggurat
    generator emits standard normals directly, so the sequence generator is a
    plain ``RandomSequenceGenerator`` over :class:`ZigguratRng`.
    """

    #: # C++ parity: ``typedef ZigguratRng rng_type``.
    rng_type: ClassVar[type] = ZigguratRng
    #: # C++ parity: ``typedef RandomSequenceGenerator<rng_type> rsg_type``.
    rsg_type: ClassVar[type] = RandomSequenceGenerator

    #: # C++ parity: ``enum { allowsErrorEstimate = 1 }``. The Ziggurat draws
    #: are i.i.d., so the sample standard error is meaningful.
    allows_error_estimate: ClassVar[int] = 1

    @staticmethod
    def make_sequence_generator(
        dimension: int, seed: int
    ) -> RandomSequenceGenerator[ZigguratRng]:
        """Build the standard-normal sequence generator.

        # C++ parity: ``make_sequence_generator`` (zigguratrng.hpp:70-73),
        # which calls ``rsg_type(dimension, seed)`` — the
        # ``RandomSequenceGenerator(Size, BigNatural)`` overload, i.e. it
        # constructs a ``ZigguratRng`` from the seed.
        """
        return RandomSequenceGenerator(dimension, ZigguratRng(seed))


__all__ = ["Ziggurat", "ZigguratRng"]
