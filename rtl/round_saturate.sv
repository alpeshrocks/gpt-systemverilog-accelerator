// The last two stages of the requantiser: shift, then round and saturate.
// `in_sat` belongs to the data that entered one cycle earlier.
module round_saturate #(
    parameter int AW = 12,
    parameter int PW = 49
) (
    input  logic                 clk,
    input  logic signed [PW-1:0] in_data,
    input  logic [5:0]           in_shift,
    input  logic [1:0]           in_sat,
    output logic signed [15:0]   out_data
);
  logic signed [PW:0] shifted;  // bit 0 is the last bit shifted out
  logic overflow;
  logic signed [16:0] rounded, top;

  assign overflow = shifted[PW:16] != {(PW - 15) {shifted[PW]}};
  assign rounded = 17'(signed'(shifted[16:1])) + 17'(shifted[0]);
  always_comb begin
    case (in_sat)
      gc_pkg::SAT_8:   top = 17'sd127;
      gc_pkg::SAT_ACT: top = 17'((1 << (AW - 1)) - 1);
      default:         top = 17'sd32767;
    endcase
  end

  always_ff @(posedge clk) begin
    shifted <= $signed({in_data, 1'b0}) >>> in_shift;
    if (overflow) out_data <= shifted[PW] ? 16'(~top) : 16'(top);
    else if (rounded > top) out_data <= 16'(top);
    else if (rounded < ~top) out_data <= 16'(~top);
    else out_data <= rounded[15:0];
  end
endmodule
