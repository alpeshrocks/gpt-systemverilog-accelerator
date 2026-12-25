// Random byte writes and word reads against a plain model of the memory.
module tb_kv_mem;
  localparam int N = 8, DEPTH = 32;
  logic clk = 0, we;
  logic [4:0] waddr, raddr, raddr_q;
  logic [2:0] wlane;
  logic [7:0] wdata;
  logic [N*8-1:0] rdata, model[0:DEPTH-1];
  logic read_q;
  int checks = 0;
  kv_mem #(.N(N), .DEPTH(DEPTH)) dut (.*);
  always #5 clk = ~clk;
  initial begin
    we = 1;
    for (int a = 0; a < DEPTH; a++)
      for (int l = 0; l < N; l++) begin
        {waddr, wlane, wdata} = {5'(a), 3'(l), 8'($urandom)};
        model[a][l*8+:8] = wdata;
        @(negedge clk);
      end
    for (int i = 0; i < 4000; i++) begin
      we = $urandom % 3 == 0;
      {waddr, wlane, wdata, raddr} = 21'($urandom);
      if (we) model[waddr][wlane*8+:8] = wdata;
      @(negedge clk);
      if (!we) begin
        if (rdata !== model[raddr]) $fatal(1, "word %0d: %h, expected %h", raddr, rdata, model[raddr]);
        checks = checks + 1;
      end
    end
    $display("PASS %0d reads", checks);
    $finish;
  end
endmodule
