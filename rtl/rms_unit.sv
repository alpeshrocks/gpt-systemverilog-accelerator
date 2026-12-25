// RMSNorm for one vector, sent twice. The first pass sums the squares and looks up the
// inverse square root; the second pass scales every element by it. The passes never overlap,
// so one multiplier serves both: x * x, then x * root.
// Writing the sum as m * 4**e with m in [1, 4) gives sum ** -0.5 = m ** -0.5 * 2 ** -e.
module rms_unit #(
    parameter int SUMW = 40
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               clear,
    input  logic               in_valid,
    input  logic               in_last,
    input  logic signed [15:0] in_data,
    input  logic [31:0]        epsilon,
    output logic               out_valid,  // stays high until `clear`
    output logic [4:0]         exponent,
    output logic signed [31:0] product     // in_data * root, one cycle later
);
  logic [14:0] root;  // inverse square root, 15 fraction bits
  logic signed [15:0] factor;
  logic [SUMW-1:0] total;
  logic v1, l1, l2, l3;
  logic [4:0] e, e_q;
  logic [8:0] mantissa;
  logic [SUMW+6:0] wide;

  always_comb begin
    e = '0;
    for (int i = 0; i < SUMW / 2; i++) if (total[2*i+:2] != 0) e = 5'(i);
  end
  assign factor = out_valid ? {1'b0, root} : in_data;
  assign wide = ({total, 7'b0} >> {e, 1'b0});

  rom_sync #(.W(15), .AW(9), .FILE("rtl/luts/rsqrt.hex")) u_table (
      .clk, .addr(mantissa), .data(root)
  );

  always_ff @(posedge clk) begin
    product <= in_data * factor;
    if (clear) total <= SUMW'(epsilon);
    else if (v1) total <= total + SUMW'(unsigned'(product));
    mantissa <= wide[8:0];
    e_q      <= e;
    exponent <= e_q;
    if (!rst_n || clear) {v1, l1, l2, l3, out_valid} <= '0;
    else {v1, l1, l2, l3, out_valid} <= {in_valid, in_valid && in_last, l1, l2, out_valid || l3};
  end
endmodule
