// Synthesis harness for place and route. The core has several hundred port bits and the
// package has 39 pins, so the inputs come from a shift register and the outputs fold into
// one pin. It gives timing numbers for the core; it is not a usable board design.
module pins #(
    parameter int N          = 4,
    parameter int CTX        = 64,
    parameter int KV_DEPTH   = 2048,
    parameter int VBUF_DEPTH = 512,
    parameter int XBUF_DEPTH = 64,
    parameter int PROG_DEPTH = 32
) (
    input  logic clk,
    input  logic rst_n,
    input  logic serial_in,
    output logic serial_out
);
  localparam int INW = 7 + $clog2(PROG_DEPTH) + gc_pkg::INSTR_W + 32 + 13 + $clog2(CTX) + N * 8;
  localparam int OUTW = 4 + 13 + 16 + 13 + 1 + 40 + 1 + $clog2(PROG_DEPTH) + 3;
  logic [INW-1:0] in_q;
  localparam int GROUPS = (OUTW + 3) / 4;
  logic [OUTW-1:0] out;
  logic [GROUPS*4-1:0] padded;
  logic [GROUPS-1:0] parity;
  assign padded = (GROUPS * 4)'(out);
  always_ff @(posedge clk) begin
    in_q <= {in_q[INW-2:0], serial_in};
    for (int g = 0; g < GROUPS; g++) parity[g] <= ^padded[g*4+:4];
    serial_out <= ^parity;
  end

  logic prog_we, prefetch, start, want_logits, req_ready, rsp_valid, unused_bit;
  logic [$clog2(PROG_DEPTH)-1:0] prog_addr;
  logic [gc_pkg::INSTR_W-1:0] prog_data;
  logic [31:0] epsilon;
  logic [12:0] token;
  logic [$clog2(CTX)-1:0] position;
  logic [N*8-1:0] rsp_data;
  assign {prog_we, prefetch, start, want_logits, req_ready, rsp_valid, unused_bit, prog_addr,
          prog_data, epsilon, token, position, rsp_data} = in_q;

  logic busy, done, logit_valid, req_valid, rsp_ready, stat_active, stat_array_busy;
  logic stat_stall_memory, stat_stall_drain;
  logic [12:0] logit_index, best_token;
  logic signed [15:0] logit_data;
  logic [19:0] req_addr, req_len;
  logic [$clog2(PROG_DEPTH)-1:0] stat_pc;
  assign out = {busy, done, logit_valid, req_valid, logit_index, logit_data, best_token, rsp_ready,
                req_addr, req_len, stat_active, stat_pc, stat_array_busy, stat_stall_memory,
                stat_stall_drain};

  gpt_core #(
      .N(N), .CTX(CTX), .KV_DEPTH(KV_DEPTH), .VBUF_DEPTH(VBUF_DEPTH), .XBUF_DEPTH(XBUF_DEPTH),
      .PROG_DEPTH(PROG_DEPTH)
  ) u_core (.*);
endmodule
