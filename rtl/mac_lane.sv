// One multiply-accumulate lane: acc += a * b, restarted by `first`, copied out by `last`.
// The formal proof in formal/mac_lane.sby shows that ACCW bits cannot overflow for sums
// of up to MAX_TERMS products.
module mac_lane #(
    parameter int AW        = 12,
    parameter int ACCW      = 32,
    parameter int MAX_TERMS = 1024  // longest sum; used by the proof only
) (
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic                   in_valid,
    input  logic                   in_first,
    input  logic                   in_last,
    input  logic signed [7:0]      in_a,
    input  logic signed [AW-1:0]   in_b,
    output logic signed [ACCW-1:0] out_acc  // holds the last finished sum
);
  logic signed [AW+7:0] product;
  logic valid_q, first_q, last_q;
  logic signed [ACCW-1:0] acc, sum;

  assign sum = first_q ? ACCW'(product) : acc + ACCW'(product);

  always_ff @(posedge clk) begin
    product <= in_a * in_b;
    first_q <= in_first;
    last_q  <= in_last;
    if (valid_q) acc <= sum;
    if (valid_q && last_q) out_acc <= sum;
    if (!rst_n) valid_q <= 1'b0;
    else valid_q <= in_valid;
  end

`ifdef FORMAL
  // The same sum in 48 bits, which cannot overflow in MAX_TERMS steps. The only assumption
  // about the user is the length of a sum; operands and gaps are arbitrary.
  localparam longint LARGEST = 64'd1 << (AW + 6);  // |a * b| <= 2**7 * 2**(AW-1)
  logic signed [47:0] exact;
  logic [10:0] terms_in, terms;
  logic past_reset = 1'b0;
  always_ff @(posedge clk) begin
    past_reset <= 1'b1;
    if (!rst_n) terms_in <= '0;
    else if (in_valid) terms_in <= in_first ? 11'd1 : terms_in + 11'd1;
    if (!rst_n) {terms, exact} <= '0;
    else if (valid_q) begin
      terms <= first_q ? 11'd1 : terms + 11'd1;
      exact <= first_q ? 48'(product) : exact + 48'(product);
    end
  end
  always_comb begin
    if (!past_reset) assume (!rst_n);
    if (in_valid) assume (in_first || (terms_in != 0 && terms_in < MAX_TERMS));
  end
  logic nonempty;
  assign nonempty = terms != 0;
  always_ff @(posedge clk) begin
    if (past_reset && rst_n) begin
      if (valid_q) assert (48'(product) <= LARGEST && 48'(product) >= -LARGEST);
      assert (terms_in <= MAX_TERMS);
      assert (terms <= MAX_TERMS);
      if (valid_q && !first_q) assert (terms_in == terms + 11'd1);
      if (!valid_q) assert (terms_in == terms);
      assert (exact <= $signed({37'd0, terms}) * LARGEST);
      assert (exact >= -$signed({37'd0, terms}) * LARGEST);
      if (nonempty) assert (48'(acc) == exact);  // the property that matters
    end
  end
`endif
endmodule
