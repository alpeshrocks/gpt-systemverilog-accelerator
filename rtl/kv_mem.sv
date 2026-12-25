// Key or value memory: writes one byte lane, reads a whole word of N bytes.
// Keys arrive one channel at a time but are read N token positions at a time, so the
// write side needs byte enables and the read side needs the full width. The program never
// reads and writes the same memory in one instruction, so a single port is enough, which
// lets large FPGA memories (UltraRAM, iCE40 SPRAM) hold it.
module kv_mem #(
    parameter int N     = 16,
    parameter int DEPTH = 512,
    parameter int AW    = $clog2(DEPTH)
) (
    input  logic                 clk,
    input  logic                 we,
    input  logic [AW-1:0]        waddr,
    input  logic [$clog2(N)-1:0] wlane,
    input  logic [7:0]           wdata,
    input  logic [AW-1:0]        raddr,
    output logic [N*8-1:0]       rdata   // not updated while writing
);
  logic [N*8-1:0] mem[0:DEPTH-1];
  logic [AW-1:0] addr;
  assign addr = we ? waddr : raddr;
  always_ff @(posedge clk) begin
    if (we) begin
      for (int l = 0; l < N; l++) if (32'(wlane) == l) mem[addr][l*8+:8] <= wdata;
    end else rdata <= mem[addr];
  end
endmodule
