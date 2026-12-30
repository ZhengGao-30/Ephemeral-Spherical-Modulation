"""RS fixtures use an independent polynomial multiplier, never vendor GF tables."""
import unittest
import numpy as np
import codec
import modulation
from vendor import reedsolo


def mul(a,b):
    result=0
    while b:
        if b&1: result^=a
        b>>=1; a<<=1
        if a&256:a^=0x11d
    return result


def polynomial_encoder(payload):
    generator=[1];root=1
    for _ in range(64):
        next_g=[0]*(len(generator)+1)
        for i,c in enumerate(generator):
            next_g[i]^=c;next_g[i+1]^=mul(c,root)
        generator=next_g;root=mul(root,2)
    divided=list(payload)+[0]*64
    for i in range(len(payload)):
        factor=divided[i]
        for j,c in enumerate(generator):divided[i+j]^=mul(factor,c)
    return bytes(payload)+bytes(divided[-64:])


class Tests(unittest.TestCase):
    def setUp(self):
        self.payload=bytes(range(64));self.message=codec.unpack(self.payload,512)
        self.coded=codec.encode(self.message)

    def test_independent_polynomial_fixture_and_shortening(self):
        code=codec.pack(self.coded,1024)
        self.assertEqual(code,polynomial_encoder(self.payload))
        self.assertEqual(code,polynomial_encoder(bytes(127)+self.payload)[127:])
        self.assertEqual(len(code),128);self.assertEqual(code[:64],self.payload)
        self.assertEqual(1024*16,16384);self.assertEqual(512/16384,1/32)

    def test_all_zero_to_32_symbol_errors(self):
        original=bytearray(codec.pack(self.coded,1024))
        # Interleave systematic and parity positions; every position is unique.
        positions=[x for pair in zip(range(32),range(64,96)) for x in pair]
        for count in range(33):
            corrupted=original.copy()
            for j,pos in enumerate(positions[:count]):corrupted[pos]^=(j*7+1)%255+1
            decoded,info=codec.decode(codec.unpack(corrupted,1024))
            np.testing.assert_array_equal(decoded,self.message)
            self.assertEqual(info['status'],'returned')
            self.assertEqual(info['corrected_symbols'],count)

    def test_fixed_33_symbol_failure_is_retained(self):
        corrupted=bytearray(codec.pack(self.coded,1024))
        for pos in range(33):corrupted[pos]^=0x7b
        result,info=codec.decode(codec.unpack(corrupted,1024))
        self.assertIsNone(result);self.assertEqual(info['status'],'rs_failure')
        row=codec.metrics(result,self.message)
        self.assertEqual(row['correct_bits'],0)
        self.assertTrue(row['decoder_erasure']);self.assertFalse(row['delivered_exact'])

    def test_beyond_radius_miscorrection_is_returned_not_oracle_rejected(self):
        other=self.message.copy();other[0]=~other[0]
        first=np.frombuffer(codec.pack(self.coded,1024),dtype=np.uint8).copy()
        second=np.frombuffer(codec.pack(codec.encode(other),1024),dtype=np.uint8)
        differing=np.flatnonzero(first!=second)
        self.assertEqual(len(differing),65)
        received=first.copy();received[differing[:33]]=second[differing[:33]]
        prediction,info=codec.decode(codec.unpack(received.tobytes(),1024))
        np.testing.assert_array_equal(prediction,other)
        row=codec.metrics(prediction,self.message)
        self.assertTrue(row['decoder_returned']);self.assertFalse(row['decoder_erasure'])
        self.assertEqual(row['correct_bits'],511);self.assertFalse(row['delivered_exact'])

    def test_packing_and_reject_wrong_length(self):
        np.testing.assert_array_equal(codec.unpack(b'\x80'+bytes(63),512)[:8],[1,0,0,0,0,0,0,0])
        self.assertEqual(codec.pack(self.message,512),self.payload)
        for value in (np.zeros(511,dtype=bool),np.full(512,2,dtype=np.uint8),np.zeros(512,dtype=float)):
            with self.assertRaises(ValueError):codec.encode(value)
        with self.assertRaises(ValueError):codec.decode(np.zeros(1023,dtype=bool))

    def test_matched_three_modulations_energy_and_clean_decode(self):
        key=bytes(range(32));nonce=bytes(range(12));seed=713
        g=np.random.default_rng(seed).standard_normal((128,128))
        expected=(g*g).sum(axis=1)
        for method in modulation.METHODS:
            z,state,coded=modulation.encode(method,self.message,key,nonce,seed)
            np.testing.assert_array_equal(coded,self.coded)
            np.testing.assert_allclose((z*z).sum(axis=1),expected,atol=1e-10,rtol=1e-12)
            recovered,details=modulation.decode(method,z,state)
            np.testing.assert_array_equal(recovered,self.message)
            np.testing.assert_array_equal(details['coded_bits'],self.coded)
            self.assertNotIn('message',state);self.assertNotIn('amplitude_seed',state)
            if method!='half_normal_rs':
                expected_analog=modulation.original._apply_factors(z,modulation.original._factors(key,nonce),inverse=True)
                signs=np.tile(2*self.coded.astype(float)-1,16).reshape(128,128)
                target=signs*np.abs(g) if method=='rotated_half_normal_rs' else signs*np.linalg.norm(g,axis=1,keepdims=True)/np.sqrt(128)
                np.testing.assert_allclose(expected_analog,target,atol=1e-12,rtol=1e-12)

    def test_zero_tie_and_no_truth_in_decoder(self):
        key=bytes(32);nonce=bytes(12)
        state=modulation.decoder_state('half_normal_rs',key,nonce)
        bits,scores=modulation.demap('half_normal_rs',np.zeros((128,128)),state)
        self.assertFalse(bits.any())
        prediction,_=modulation.decode('half_normal_rs',np.zeros((128,128)),state)
        self.assertFalse(prediction.any()) # Valid zero codeword, not an erasure.
        with self.assertRaises(ValueError):
            modulation.decode('half_normal_rs',np.zeros((128,128)),dict(state,truth=self.message.tolist()))

    def test_safety_and_decoder_erasure_are_distinct(self):
        row=codec.metrics(None,self.message,True)
        self.assertTrue(row['safety_erasure']);self.assertFalse(row['decoder_erasure'])
        self.assertIsNone(row['conditional_bit_accuracy'])
        with self.assertRaises(ValueError):codec.metrics(self.message,self.message,True)

if __name__=='__main__':unittest.main()
