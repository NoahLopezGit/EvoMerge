"""AVX-VNNI over blocks of 32 destination neurons, with four inputs per lane."""
import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic
from players.nback.drivers.int8_fast import SUPPORTED


@intrinsic
def _block(typingctx, x, packed, dst):
    """One contiguous packed block of shape (width/4, 32, 4) -> 32 dot products."""
    if (not SUPPORTED or x != types.uint8[::1] or packed != types.int8[::1]
            or dst != types.int32[::1]):
        raise TypeError("Expected AVX-VNNI and contiguous state, weights and result")

    def generate(context, builder, sig, args):
        def array(i):
            return context.make_array(sig.args[i])(context, builder, value=args[i])
        i32 = ir.IntType(32)
        vec = ir.VectorType(i32, 8)
        name = 'llvm.x86.avx512.vpdpbusd.256'
        dot = builder.module.globals.get(name) or ir.Function(
            builder.module, ir.FunctionType(vec, [vec]*3), name)
        src = builder.bitcast(array(0).data, i32.as_pointer())
        weights = builder.bitcast(array(1).data, vec.as_pointer())
        out = builder.bitcast(array(2).data, vec.as_pointer())
        groups = builder.udiv(array(0).nitems, context.get_constant(types.intp, 4))
        acc = [cgutils.alloca_once(builder, vec) for _ in range(4)]
        for a in acc:
            builder.store(ir.Constant(vec, None), a)
        with cgutils.for_range(builder, groups) as loop:
            word = builder.load(builder.gep(src, [loop.index]), align=1)
            v = builder.insert_element(ir.Constant(vec, None), word, ir.Constant(i32, 0))
            broadcast = builder.shuffle_vector(v, v, ir.Constant(vec, [0]*8))
            base = builder.mul(loop.index, context.get_constant(types.intp, 4))
            for j, a in enumerate(acc):
                index = builder.add(base, context.get_constant(types.intp, j))
                w = builder.load(builder.gep(weights, [index]), align=1)
                builder.store(builder.call(dot, [builder.load(a), broadcast, w]), a)
        for j, a in enumerate(acc):
            builder.store(builder.load(a), builder.gep(out, [ir.Constant(i32, j)]), align=1)
        return context.get_dummy_value()
    return types.void(x, packed, dst), generate


@njit
def _pack(matrix, start, width, packed, bias):
    # Byte offset compensates for unsigned state. Keep original genomes unchanged.
    for i in range(len(matrix)):
        correction = 127*np.int32(matrix[i,-1])
        for j in range(width//4):
            pos = j*128 + (i%32)*4
            for lane in range(4):
                w = matrix[i,start+4*j+lane]
                packed[i//32,pos+lane] = w
                correction -= 128*np.int32(w)
        bias[i] = correction


@njit(nogil=True)
def simulate(h, o, rates, steps, stream, answers, mult, lut, hits, x, drive, bias, tmp, packed, trace=None):
    n = len(x)
    blocks = n//32
    if (n == 0 or n%32 or h.shape != (n,n+4) or o.shape[1] != n+1
            or packed.shape != (blocks+(len(o)+31)//32,32*n)
            or len(tmp)<max(n,((len(o)+31)//32)*32)):
        raise ValueError("Invalid packed kernel dimensions")
    x.fill(128)
    _pack(h, 3, n, packed[:blocks], drive[0])
    _pack(o, 0, n, packed[blocks:], bias)
    for i in range(n):
        correction = drive[0,i]
        for j in range(4):
            drive[j,i] = correction + 127*(np.int32(h[i,j%2]) + (j//2)*h[i,2])
    for t,b in enumerate(stream):
        for tick in range(steps):
            a = b+2*(tick==0)
            for j in range(blocks):
                _block(x,packed[j],tmp[j*32:])
            for i in range(n):
                total = tmp[i]+drive[a,i]
                idx = (total*mult[i]+(1<<23))>>24
                cand = lut[1024+min(1024,max(-1024,idx))]
                rate = np.int32(rates[i])
                val = (127-rate)*(np.int32(x[i])-128)+rate*np.int32(cand)
                x[i] = (val+16129+63)//127+1
            if trace is not None:
                trace[t,tick] = x
        for j in range((len(o)+31)//32):
            _block(x,packed[blocks+j],tmp[j*32:])
        if answers is None:
            for i in range(min(t,len(o))):
                hits[i] += (tmp[i]+bias[i]>0) == stream[t-i-1]
        else:
            for i in range(len(o)):
                answers[t,i] = tmp[i]+bias[i]>0
