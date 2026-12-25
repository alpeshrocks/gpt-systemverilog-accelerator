// Simulation top: the core next to its weight memory. The memory is outside the chip.
module chip_sim #(
    parameter int N          = 16,
    parameter int AW         = 12,
    parameter int CTX        = 64,
    parameter int KV_DEPTH   = 512,
    parameter int VBUF_DEPTH = 512,
    parameter int XBUF_DEPTH = 64,
    parameter int PROG_DEPTH = 64,
    parameter int WMEM_DEPTH = 16384
) (
    input  logic                          clk,
    input  logic                          rst_n,
    input  logic                          load_we,
    input  logic [19:0]                   load_addr,
    input  logic [N*8-1:0]                load_data,
    input  logic [15:0]                   latency,
    input  logic [7:0]                    gap,
    input  logic [15:0]                   refresh_interval,
    input  logic [15:0]                   refresh_length,
    input  logic                          prog_we,
    input  logic [$clog2(PROG_DEPTH)-1:0] prog_addr,
    input  logic [gc_pkg::INSTR_W-1:0]    prog_data,
    input  logic [31:0]                   epsilon,
    input  logic                          prefetch,
    input  logic                          start,
    input  logic [12:0]                   token,
    input  logic [$clog2(CTX)-1:0]        position,
    input  logic                          want_logits,
    output logic                          busy,
    output logic                          done,
    output logic                          logit_valid,
    output logic [12:0]                   logit_index,
    output logic signed [15:0]            logit_data,
    output logic [12:0]                   best_token,
    output logic                          stat_active,
    output logic [$clog2(PROG_DEPTH)-1:0] stat_pc,
    output logic                          stat_array_busy,
    output logic                          stat_stall_memory,
    output logic                          stat_stall_drain
);
  logic req_valid, req_ready, rsp_valid, rsp_ready;
  logic [19:0] req_addr, req_len;
  logic [N*8-1:0] rsp_data;

`ifdef NETLIST
  // The synthesised core: gates with fixed parameters instead of the source.
  gpt_core u_core (.*);
`else
  gpt_core #(
      .N(N), .AW(AW), .CTX(CTX), .KV_DEPTH(KV_DEPTH), .VBUF_DEPTH(VBUF_DEPTH),
      .XBUF_DEPTH(XBUF_DEPTH), .PROG_DEPTH(PROG_DEPTH)
  ) u_core (.*);
`endif

  wmem_model #(.N(N), .DEPTH(WMEM_DEPTH)) u_weights (.*);
endmodule
