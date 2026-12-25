// Read-only table with a registered output, written so that tools infer block RAM.
module rom_sync #(
    parameter int W    = 16,
    parameter int AW   = 8,
    parameter     FILE = ""
) (
    input  logic          clk,
    input  logic [AW-1:0] addr,
    output logic [W-1:0]  data
);
  logic [W-1:0] mem[0:(1<<AW)-1];
  initial $readmemh(FILE, mem);
  always_ff @(posedge clk) data <= mem[addr];
endmodule
