// Softmax without a normalisation pass.
//   1. While scores are written, track their maximum.
//   2. While the weighted sum runs, turn score s into e = 2 ** (s - max) on the fly and
//      add up the e values.
//   3. Hand 1 / sum to the requantiser, which divides the finished weighted sums.
// Scores are in log2 units, so the integer part of (max - s) is a plain right shift.
module softmax_unit #(
    parameter int AW   = 12,
    parameter int SUMW = 20
) (
    input  logic               clk,
    input  logic               rst_n,
    // step 1
    input  logic               clear,
    input  logic               score_valid,
    input  logic signed [15:0] score,
    // step 2: result three cycles after `exp_valid`
    input  logic               exp_valid,
    input  logic               exp_sum,    // include in the total
    input  logic               exp_last,   // last element of the total
    input  logic signed [15:0] exp_score,
    output logic [AW-1:0]      weight,     // never negative
    // step 3
    output logic               recip_valid,  // stays high until `clear`
    output logic [15:0]        recip_mult,
    output logic [5:0]         recip_exp
);
  logic signed [15:0] max;
  always_ff @(posedge clk) begin
    if (clear) max <= 16'sh8000;
    else if (score_valid && score > max) max <= score;
  end

  logic [16:0] distance;
  logic [15:0] mantissa;
  logic [8:0] whole;
  logic [4:0] shift;
  logic [16:0] scaled;
  logic v1, v2, v3, last1, last2, last3;
  assign shift = 5'(16 - AW) + ((whole > 9'd16) ? 5'd16 : 5'(whole));
  assign scaled = (shift > 5'd16) ? 17'd0
                : (17'(mantissa) + ((shift == 0) ? 17'd0 : 17'd1 << (shift - 5'd1))) >> shift;
  rom_sync #(.W(16), .AW(8), .FILE("rtl/luts/exp2.hex")) u_exp2 (
      .clk, .addr(distance[7:0]), .data(mantissa)
  );

  logic [SUMW-1:0] total;
  always_ff @(posedge clk) begin
    distance <= 17'(max) - 17'(exp_score);
    whole    <= distance[16:8];
    weight   <= AW'(scaled);
    {last1, last2, last3} <= {exp_last, last1, last2};
    if (clear) total <= '0;
    else if (v3) total <= total + SUMW'(weight);
    if (!rst_n) {v1, v2, v3} <= '0;
    else {v1, v2, v3} <= {exp_valid && exp_sum, v1, v2};
  end

  // Reciprocal: find the leading one, look up the next eight bits.
  logic [4:0] lead, lead_q;
  logic r1, r2, r3;
  logic [SUMW-1:0] aligned;
  always_comb begin
    lead = '0;
    for (int i = 0; i < SUMW; i++) if (total[i]) lead = 5'(i);
  end
  rom_sync #(.W(16), .AW(8), .FILE("rtl/luts/reciprocal.hex")) u_recip (
      .clk, .addr(aligned[SUMW-2-:8]), .data(recip_mult)
  );
  always_ff @(posedge clk) begin
    aligned   <= total << (5'(SUMW - 1) - lead);
    lead_q    <= lead;
    recip_exp <= 6'(lead_q);
    if (!rst_n || clear) {r1, r2, r3, recip_valid} <= '0;
    else {r1, r2, r3, recip_valid} <= {v3 && last3, r1, r2, recip_valid || r3};
  end
endmodule
