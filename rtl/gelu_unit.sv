// GELU as max(y, 0) - d(|y|). The correction d is even, below 0.17 and zero past |y| = 4,
// so a table of 512 small numbers replaces a table of the whole function.
module gelu_unit #(
    parameter int AW   = 12,
    parameter int TAGW = 13
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               in_valid,
    input  logic signed [15:0] in_data,  // Q4.11
    input  logic [TAGW-1:0]    in_tag,
    input  logic [2:0]         out_shift,
    output logic               out_valid,
    output logic signed [15:0] out_data,  // saturated to AW bits
    output logic [TAGW-1:0]    out_tag
);
  localparam logic signed [17:0] TOP = 18'((1 << (AW - 1)) - 1);

  logic v1, near_zero;
  logic signed [16:0] rect;
  logic [16:0] magnitude;
  logic [8:0] correction;
  logic [TAGW-1:0] tag1;
  logic signed [17:0] value, rounded;

  assign magnitude = in_data[15] ? -17'(in_data) : 17'(in_data);

  rom_sync #(.W(9), .AW(9), .FILE("rtl/luts/gelu.hex")) u_table (
      .clk, .addr(magnitude[12:4]), .data(correction)
  );

  assign value = 18'(rect) - (near_zero ? 18'(correction) : 18'sd0);
  assign rounded = (value + ((out_shift == 0) ? 18'sd0 : 18'sd1 <<< (out_shift - 3'd1)))
                   >>> out_shift;

  always_ff @(posedge clk) begin
    rect      <= in_data[15] ? 17'sd0 : 17'(in_data);
    near_zero <= magnitude < 17'd8192;
    tag1      <= in_tag;
    out_tag   <= tag1;
    if (rounded > TOP) out_data <= 16'(TOP);
    else if (rounded < ~TOP) out_data <= 16'(~TOP);
    else out_data <= rounded[15:0];
    if (!rst_n) {v1, out_valid} <= '0;
    else {v1, out_valid} <= {in_valid, v1};
  end
endmodule
