// N lanes that share one broadcast operand. Matrix products, attention scores and the
// weighted sum of values are all "vector times scalar, accumulate", so one array does all.
module mac_array #(
    parameter int N    = 16,
    parameter int AW   = 12,
    parameter int ACCW = 32
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 in_valid,
    input  logic                 in_first,
    input  logic                 in_last,
    input  logic [N*8-1:0]       in_a,
    input  logic signed [AW-1:0] in_b,
    output logic                 out_valid,  // pulse: out_acc holds a new set of sums
    output logic [N*ACCW-1:0]    out_acc
);
  for (genvar l = 0; l < N; l++) begin : g_lane
    logic signed [7:0] a;
    logic signed [ACCW-1:0] acc;
    assign a = in_a[l*8+:8];
    mac_lane #(.AW(AW), .ACCW(ACCW)) u_lane (
        .clk, .rst_n, .in_valid, .in_first, .in_last,
        .in_a(a), .in_b(in_b), .out_acc(acc)
    );
    assign out_acc[l*ACCW+:ACCW] = acc;
  end

  logic last_q;
  always_ff @(posedge clk) begin
    if (!rst_n) {last_q, out_valid} <= 2'b00;
    else {last_q, out_valid} <= {in_valid && in_last, last_q};
  end
endmodule
