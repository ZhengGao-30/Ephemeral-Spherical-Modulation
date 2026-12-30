import unittest
import numpy as np
import codec


class CodecTests(unittest.TestCase):
    def test_paper_parameters(self):
        p = codec.parameters()
        self.assertEqual((p["g"],p["r"],p["test_bits"],p["generator_columns"],p["max_bp_iter"]), (39,15777,17,568,8))

    def test_none_is_not_a_prediction(self):
        msg = np.zeros(512, dtype=bool)
        out = codec.metrics(None, msg)
        self.assertIsNone(out["bit_accuracy"])
        self.assertEqual(out["delivered_bit_accuracy"], 0)
        self.assertFalse(out["exact"])
        self.assertEqual(out["status"], "decoder_erasure")
        self.assertEqual(codec.metrics(None,msg,True)["status"], "safety_erasure")

    def test_posterior_formula_and_no_mutation(self):
        from scipy.special import erf
        z = np.linspace(-8, 8, 16384).reshape(128,128)
        copy = z.copy()
        got = codec.posteriors(z).numpy()
        np.testing.assert_array_equal(got, erf(z.flatten()/np.sqrt(7.5)))
        np.testing.assert_array_equal(z, copy)

    def test_rng_isolation_and_replay(self):
        key = bytes(range(32))
        msg = np.random.default_rng(42).integers(0,2,512).astype(bool)
        np.random.seed(54)
        state = np.random.get_state()
        a = codec.encode(msg,key,7123)
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])
        np.testing.assert_array_equal(a, codec.encode(msg,key,7123))
        self.assertFalse(np.array_equal(a, codec.encode(msg,key,7124)))

    def test_official_direct_equivalence(self):
        prc, gaussian = codec.modules()
        key = bytes(range(32))
        msg = np.random.default_rng(86).integers(0,2,512).astype(bool)
        with codec.randomness(912):
            expected = gaussian.sample(prc.Encode(codec.keys(key)[0],message=msg.astype(np.uint8))).numpy().reshape(128,128)
        np.testing.assert_array_equal(codec.encode(msg,key,912), expected)
        direct = prc.Decode(codec.keys(key)[1], codec.posteriors(expected))
        decoded = codec.decode(expected,key)
        np.testing.assert_array_equal(decoded,direct)
        np.testing.assert_array_equal(decoded,msg)

    def test_key_matrix_parity_and_reproducibility(self):
        key = bytes([17])*32
        first = codec.keys(key,n=256,bits=16)
        generator, checks = first[1][0], first[1][1]
        np.testing.assert_array_equal((checks @ np.asarray(generator, dtype=np.int64)) % 2, 0)
        codec.keys.cache_clear()
        second = codec.keys(key,n=256,bits=16)
        np.testing.assert_array_equal(first[0][0],second[0][0])
        np.testing.assert_array_equal(first[0][1],second[0][1])

    def test_invalid_predictions_rejected(self):
        msg = np.zeros(512,dtype=bool)
        with self.assertRaises(ValueError): codec.metrics(np.zeros(511,dtype=bool), msg)
        with self.assertRaises(ValueError): codec.metrics(msg,msg,True)


if __name__ == "__main__":
    unittest.main()
