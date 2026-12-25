// Rotary embedding on the fly. Channels arrive in order, one per cycle at most; each
// even/odd pair is rotated by position * frequency and leaves one value per cycle, so
// the rotation adds latency but no cycles. The angle is a 24-bit phase in turns, and one
// quarter-wave table read twice supplies sine and cosine.
module rope_unit #(
    parameter int AW   = 12,
    parameter int HD   = 32,
    parameter int POSW = 8,
    parameter int TAGW = 13
) (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               in_valid,
    input  logic signed [15:0] in_data,
    input  logic [TAGW-1:0]    in_tag,   // channel number; bit 0 tells even from odd
    input  logic [POSW-1:0]    position,
    input  logic               to_byte,  // keys keep 8 bits, queries keep AW bits
    output logic               out_valid,
    output logic signed [15:0] out_data,
    output logic [TAGW-1:0]    out_tag
);
  localparam int PAIRW = $clog2(HD / 2);
  localparam int SB = 10;  // address bits of the quarter-wave table

  // Stage 1: collect a pair.
  logic signed [15:0] even1, odd1;
  logic [TAGW-1:0] tag1;
  logic v1;
  logic [23:0] frequency;
  rom_sync #(.W(24), .AW(PAIRW), .FILE("rtl/luts/rope_freq.hex")) u_freq (
      .clk, .addr(in_tag[PAIRW:1]), .data(frequency)
  );
  always_ff @(posedge clk) begin
    if (in_valid && !in_tag[0]) even1 <= in_data;
    if (in_valid && in_tag[0]) begin
      odd1 <= in_data;
      tag1 <= {in_tag[TAGW-1:1], 1'b0};
    end
    v1 <= rst_n && in_valid && in_tag[0];
  end

  // Stage 2: phase = position * frequency, modulo one turn.
  logic [23:0] phase;
  logic signed [15:0] even2, odd2;
  logic [TAGW-1:0] tag2;
  logic v2;
  always_ff @(posedge clk) begin
    phase <= 24'(frequency * position);
    {even2, odd2, tag2} <= {even1, odd1, tag1};
    v2 <= rst_n && v1;
  end

  // Stages 3 and 4: read the table for sine, then a quarter turn later for cosine.
  logic v3, v4, v5;
  logic [SB+1:0] top3, address;
  logic [SB-1:0] index;
  logic [14:0] wave;
  logic negative;
  logic signed [15:0] wave_s, sine4, sine5, even3, odd3, even4, odd4, even5, odd5;
  logic [TAGW-1:0] tag3, tag4, tag5;
  assign address = v2 ? phase[23-:SB+2] : top3 + {2'b01, {SB{1'b0}}};
  assign index = address[SB] ? ~address[SB-1:0] : address[SB-1:0];
  rom_sync #(.W(15), .AW(SB), .FILE("rtl/luts/sine.hex")) u_sine (
      .clk, .addr(index), .data(wave)
  );
  assign wave_s = negative ? -16'({1'b0, wave}) : 16'({1'b0, wave});
  always_ff @(posedge clk) begin
    top3 <= phase[23-:SB+2];
    negative <= address[SB+1];
    {even3, odd3, tag3} <= {even2, odd2, tag2};
    {even4, odd4, tag4} <= {even3, odd3, tag3};
    if (v3) sine4 <= wave_s;
    {v3, v4} <= rst_n ? {v2, v3} : 2'b00;
  end

  // Stage 5: cosine is on the table output while v4; hold the operands for two cycles.
  logic signed [15:0] cosine5;
  always_ff @(posedge clk) begin
    if (v4) begin
      cosine5 <= wave_s;
      sine5 <= sine4;
      {even5, odd5, tag5} <= {even4, odd4, tag4};
    end
    v5 <= rst_n && v4;
  end

  // Stages 6 to 8: two multipliers produce the even output, then the odd output.
  logic second, v6, v7, subtract6;
  logic signed [15:0] turn_even, turn_odd;
  logic signed [31:0] p0, p1;
  logic signed [32:0] total, rounded, total7;
  logic [TAGW-1:0] tag6, tag7;
  logic signed [15:0] limit;
  logic [4:0] drop;
  assign turn_even = second ? sine5 : cosine5;
  assign turn_odd = second ? cosine5 : sine5;
  assign total = subtract6 ? 33'(p0) - 33'(p1) : 33'(p0) + 33'(p1);
  assign drop = to_byte ? 5'(gc_pkg::COS_FRACTION + 8) : 5'(gc_pkg::COS_FRACTION + 16 - AW);
  assign rounded = (total7 + (33'sd1 <<< (drop - 5'd1))) >>> drop;
  assign limit = to_byte ? 16'sd127 : 16'((1 << (AW - 1)) - 1);
  always_ff @(posedge clk) begin
    second <= rst_n && v5;
    p0 <= even5 * turn_even;
    p1 <= odd5 * turn_odd;
    subtract6 <= !second;
    tag6 <= {tag5[TAGW-1:1], second};
    v6 <= rst_n && (v5 || second);
    total7 <= total;
    tag7 <= tag6;
    v7 <= rst_n && v6;
    if (rounded > 33'(limit)) out_data <= limit;
    else if (rounded < 33'(~limit)) out_data <= ~limit;
    else out_data <= rounded[15:0];
    out_tag <= tag7;
    out_valid <= rst_n && v7;
  end
endmodule
