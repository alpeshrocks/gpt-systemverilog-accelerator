// The rounding stage must equal the textbook definition: add half, shift, saturate.
// Data, shift and width are arbitrary; the reference below is written independently.
module requant_props (
    input logic               clk,
    input logic signed [48:0] in_data,
    input logic [5:0]         in_shift,
    input logic [1:0]         in_sat
);
  logic signed [15:0] out_data;
  round_saturate dut (.*);

  logic signed [48:0] data_q;
  logic [5:0] shift_q;
  logic [1:0] ages = 2'b00;
  logic signed [63:0] rounded, limit, expected;
  logic signed [15:0] expected_q;
  always_comb begin
    assume (in_shift <= 6'd48);
    rounded = 64'(data_q) + ((shift_q == 0) ? 64'sd0 : (64'sd1 <<< (shift_q - 6'd1)));
    rounded = rounded >>> shift_q;
    limit = (in_sat == 2'd0) ? 64'sd127 : (in_sat == 2'd1) ? 64'sd2047 : 64'sd32767;
    expected = (rounded > limit) ? limit : (rounded < -limit - 1) ? -limit - 1 : rounded;
  end
  always_ff @(posedge clk) begin
    data_q <= in_data;
    shift_q <= in_shift;
    expected_q <= expected[15:0];
    ages <= {ages[0], 1'b1};
    if (ages[1]) assert (out_data == expected_q);
  end
endmodule
