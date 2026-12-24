"""Optional AVX-VNNI implementation of the native INT8 driver at width 128."""
import numpy as np
from llvmlite import binding, ir
from numba import njit, types
from numba.extending import intrinsic
from players.nback.drivers.int8_driver import Int8Driver, LUT

SUPPORTED = binding.get_host_cpu_features().get('avxvnni', False)


@intrinsic
def _dot128(typingctx, x, w, row, offset):
    """Accumulate four 32-byte unsigned x signed products, then reduce."""
    if (not SUPPORTED or w.dtype != types.int8 or w.layout != "C"
            or x.dtype != types.uint8 or x.layout != "C"):
        raise TypeError("Requires AVX-VNNI and contiguous byte arrays")
    def generate(context, builder, sig, args):
        i32 = ir.IntType(32)
        vec = ir.VectorType(i32, 8)
        ftype = ir.FunctionType(vec, [vec]*3)
        name = 'llvm.x86.avx512.vpdpbusd.256'
        dot = builder.module.globals.get(name) or ir.Function(builder.module, ftype, name)
        def data(i):
            return context.make_array(sig.args[i])(context, builder, value=args[i]).data
        start = builder.sub(args[3], ir.Constant(args[3].type, 129))
        weights = builder.gep(data(1), [builder.add(builder.mul(args[2], args[3]), start)])
        def load(ptr,j):
            ptr = builder.gep(ptr,[ir.Constant(i32,j)])
            return builder.load(builder.bitcast(ptr,vec.as_pointer()),align=1)
        acc = ir.Constant(vec,None)
        for j in range(0,128,32):
            acc = builder.call(dot,[acc,load(data(0),j),load(weights,j)])
        for n in (4,2,1):
            shifted = builder.shuffle_vector(acc,acc,ir.Constant(vec,[(i+n)%8 for i in range(8)]))
            acc = builder.add(acc,shifted)
        return builder.extract_element(acc,ir.Constant(i32,0))
    return types.int32(x,w,row,offset),generate


@njit(nogil=True)
def _fast128(h,o,r,k,stream,answers,mult,lut):
    if (h.shape != (128,132) or o.shape[1] != 129 or len(r)!=128 or
            len(mult)!=128 or len(lut)!=2049 or answers.shape!=(len(stream),len(o))):
        raise ValueError("Invalid kernel dimensions")
    _simulate128(h, o, r, k, stream, answers, mult, lut, np.empty(0,np.int32),
                 np.empty(128,np.uint8), np.empty((4,128),np.int32),
                 np.empty(len(o),np.int32), np.empty(128,np.int32))


@njit(nogil=True)
def _simulate128(h, o, r, k, stream, answers, mult, lut, hits, x, drive, bias, tmp):
    # Encode state as unsigned by adding 128. Correct the resulting constant
    # offset once per row, combining it with bias and the four possible inputs.
    x.fill(128)
    for i in range(128):
        correction = 127*np.int32(h[i,-1])-128*h[i,3:-1].sum()
        for j in range(4):
            drive[j,i] = correction+127*(np.int32(h[i,j%2])+(j//2)*h[i,2])
    for i in range(len(o)):
        bias[i] = 127*np.int32(o[i,-1])-128*o[i,:-1].sum()
    for t,b in enumerate(stream):
        for tick in range(k):
            a = b+2*(tick==0)
            for i in range(128):
                tmp[i] = _dot128(x,h,i,132)+drive[a,i]
            for i in range(128):
                idx = (tmp[i]*mult[i]+(1<<23))>>24
                cand = lut[1024+min(1024,max(-1024,idx))]
                rate = np.int32(r[i])
                val = (127-rate)*(np.int32(x[i])-128)+rate*np.int32(cand)
                x[i] = (val+16129+63)//127+1
        if answers is None:
            for i in range(min(t,len(o))):
                bit = _dot128(x,o,i,129)+bias[i]>0
                hits[i] += bit == stream[t-i-1]
        else:
            for i in range(len(o)):
                answers[t,i] = _dot128(x,o,i,129)+bias[i]>0


class Fast128(Int8Driver):
    def predict(self,players,stream):
        if not SUPPORTED or self.hidden != 128:
            return super().predict(players,stream)
        if stream.ndim != 1 or stream.dtype.kind not in 'iu' or np.any((stream<0)|(stream>1)):
            raise ValueError("Expected binary integer stream")
        answers = np.empty((len(players),len(stream),self.outputs),bool)
        def run(pair):
            i,pid = pair
            _fast128(*self._matrices[pid],self.update_rates[pid],self.steps[pid],
                    stream,answers[i],self.mult,LUT)
        for _ in (map if self.executor is None else self.executor.map)(run,enumerate(players)):
            pass
        return answers
