// Requantisation: (acc * mult) / 2**shift, rounded half up, saturated to 8, AW or 16 bits.
// Three pipeline stages; `tag` travels with the data.
//
// The textbook form adds 2**(shift-1) before shifting, which needs a second shifter and a
// carry chain as wide as the product. Shifting first and adding the last bit shifted out
// gives the same result with a 17-bit adder; formal/requant.sby proves they agree.
module requant #(
    parameter int AW   = 12,
    parameter int ACCW = 32,
    parameter int TAGW = 13
) (
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   in_valid,
    input  logic signed [ACCW-1:0] in_acc,
    input  logic [15:0]            in_mult,
    input  logic [5:0]             in_shift,
    input  logic [1:0]             in_sat,
    input  logic [TAGW-1:0]        in_tag,
    output logic                   out_valid,
    output logic signed [15:0]     out_data,
    output logic [TAGW-1:0]        out_tag
);
  localparam int PW = ACCW + 17;

  logic v1, v2;
  logic signed [16:0] mult_s;
  logic signed [PW-1:0] product;
  logic [5:0] shift1;
  logic [1:0] sat1, sat2;
  logic [TAGW-1:0] tag1, tag2;
  assign mult_s = {1'b0, in_mult};

  round_saturate #(.AW(AW), .PW(PW)) u_round (
      .clk, .in_data(product), .in_shift(shift1), .in_sat(sat2), .out_data
  );

  always_ff @(posedge clk) begin
    product <= in_acc * mult_s;
    shift1  <= in_shift;
    {sat1, sat2} <= {in_sat, sat1};
    {tag1, tag2, out_tag} <= {in_tag, tag1, tag2};
    if (!rst_n) {v1, v2, out_valid} <= '0;
    else {v1, v2, out_valid} <= {in_valid, v1, v2};
  end
endmodule
