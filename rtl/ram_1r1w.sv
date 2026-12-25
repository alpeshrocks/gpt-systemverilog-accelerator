// Simple dual-port memory: one write port, one registered read port.
// The core never uses a word that is read in the cycle it is written, so synthesis may
// drop the collision logic (`no_rw_check`). Simulation returns unknown bits in that case,
// which would show up in the logits if the promise were ever broken.
module ram_1r1w #(
    parameter int W     = 16,
    parameter int DEPTH = 256,
    parameter int AW    = $clog2(DEPTH)
) (
    input  logic          clk,
    input  logic          we,
    input  logic [AW-1:0] waddr,
    input  logic [W-1:0]  wdata,
    input  logic [AW-1:0] raddr,
    output logic [W-1:0]  rdata
);
  (* no_rw_check *) logic [W-1:0] mem[0:DEPTH-1];
  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
`ifndef SYNTHESIS
    if (we && waddr == raddr) rdata <= 'x;
    else
`endif
    rdata <= mem[raddr];
  end
endmodule
