"""Export a fixed one-tick strict ternary checkpoint to synthesizable Verilog."""
from pathlib import Path
import json
import numpy as np


def tree(bits, width):
    if len(bits)==1:
        return bits[0]
    if not bits:
        return f"{width}'d0"
    mid=len(bits)//2
    return '('+tree(bits[:mid],width)+' + '+tree(bits[mid:],width)+')'


def export(checkpoint,config,dest):
    cfg=json.loads(config.read_text())
    d=cfg['dynamics']
    with np.load(checkpoint) as f:
        if d['mode']!='strict' or int(f['steps'])!=1:
            raise ValueError('This circuit requires strict mode and one tick')
        g=dict(f)
    n=len(g['counts'])
    m=len(g['output'])
    if m!=32 or n%32:
        raise ValueError('Expected 32 outputs and a hidden width divisible by 32')
    lines=[]
    emit=lines.append
    emit("""// Fixed one-tick strict network. Synchronous active-high reset.
// A transfer occurs on valid && ready. result[0] is 1-back.
module ternary_top(input wire clk, reset, valid, symbol,
 output wire ready, output reg done, output reg [31:0] result);
reg busy;
reg [4:0] row;
assign ready = !busy && !reset;""")
    emit(f'reg [{n-1}:0] p, neg; wire [{n-1}:0] pn, nn;')
    for i,k in enumerate(g['counts']):
        bits=[]
        for j,w in zip(g['sources'][i,:k],g['weights'][i,:k]):
            if w:
                a,b=('p','neg') if w>0 else ('neg','p')
                bits.extend([f'{a}[{j}]',f'~{b}[{j}]'])
        offset=len(bits)//2
        width=max(1,len(bits).bit_length())
        # Zero-extend each complemented bit BEFORE adding in Verilog.
        bits=["{"+str(width-1)+"'b0,"+bit+"}" for bit in bits]
        emit(f'wire [{width-1}:0] s{i} = {tree(bits,width)};')
        for target,positive in [('pn',True),('nn',False)]:
            tests=[]
            for b in (1,0):
                ext=int(g['inputs'][i,b])*d['gain']+int(g['inputs'][i,2])*d['pulse_gain']+int(g['bias'][i])
                bound=offset-ext+(1 if positive else -1)*int(g['threshold'][i])
                if bound<0 or bound>len(bits):
                    tests.append("1'b1" if (bound<0)==positive else "1'b0")
                else:
                    op='>=' if positive else '<='
                    tests.append(f'(s{i} {op} {width}\'d{bound})')
            emit(f'assign {target}[{i}] = {tests[0]} == {tests[1]} ? {tests[0]} : (symbol ? {tests[0]} : {tests[1]});' if tests[0]==tests[1] else f'assign {target}[{i}] = symbol ? {tests[0]} : {tests[1]};')
    emit(f'wire [{n-1}:0] plus, minus;')
    for j in range(n):
        for sign,key in ((1,'wp'),(-1,'wm')):
            mask=sum(1<<i for i,w in enumerate(g['output'][:,j]) if w==sign)
            emit(f"localparam [31:0] {key}{j}=32'h{mask:08x};")
        emit(f'assign plus[{j}] = (p[{j}] & wp{j}[row]) | (neg[{j}] & wm{j}[row]);')
        emit(f'assign minus[{j}] = (p[{j}] & wm{j}[row]) | (neg[{j}] & wp{j}[row]);')
    # Registered partial counts, then a second and third reduction level.
    groups=n//32
    emit('reg [4:0] r1,r2; reg en1,en2; reg [31:0] buffer_bits;')
    def counts(name):
        emit(f'reg [5:0] {name}1 [0:{groups-1}];')
        for i in range(groups):
            expr=tree(["{5'b0,"+name+f'[{j}]'+'}' for j in range(i*32,i*32+32)],6)
            emit(f'always @(posedge clk) {name}1[{i}] <= {expr};')
        blocks=(groups+5)//6
        emit(f'reg [7:0] {name}2 [0:{blocks-1}];')
        for i in range(blocks):
            expr=tree([f'{name}1[{j}]' for j in range(6*i,min(groups,6*i+6))],8)
            emit(f'always @(posedge clk) {name}2[{i}] <= {expr};')
        expr=tree([f'{name}2[{j}]' for j in range(blocks)],16)
        emit(f'wire signed [16:0] {name}_sum = {expr};')
    counts('plus')
    counts('minus')
    emit('reg signed [16:0] bias; always @* case (r2)')
    for i,v in enumerate(g['output'][:,-1]):
        emit(f"5'd{i}: bias = {int(v)};")
    emit("""endcase
wire prediction = (plus_sum + bias) > minus_sum;
always @(posedge clk) begin
 if (reset) begin
   busy<=0; done<=0; en1<=0; en2<=0; p<=0; neg<=0;
   row<=0; r1<=0; r2<=0; result<=0; buffer_bits<=0;
 end else begin
   done<=0;
   en1<=busy; en2<=en1; r1<=row; r2<=r1;
   if (valid && ready) begin
     p<=pn; neg<=nn; busy<=1; row<=0;
   end else if (busy) begin
     row<=row+1'b1;
     if (row==31) busy<=0;
   end
   if (en2) begin
     buffer_bits[r2]<=prediction;
     if (r2==31) begin
       result<={prediction,buffer_bits[30:0]};
       done<=1;
     end
   end
 end
end
endmodule""")
    dest.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','config','dest'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    export(**vars(args))
