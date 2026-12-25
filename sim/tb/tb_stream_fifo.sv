// Random producer and consumer; the consumer must see 0, 1, 2, ... without a hole.
module tb_stream_fifo;
  logic clk = 0, rst_n = 0, in_valid = 0, in_ready, out_valid, out_ready = 0;
  logic [15:0] in_data = 0, out_data, expected = 0;
  int full = 0, empty = 0;
  stream_fifo #(.W(16), .LOG2_DEPTH(2)) dut (.*);
  always #5 clk = ~clk;
  always @(posedge clk) if (rst_n) begin
    if (in_valid && in_ready) in_data <= in_data + 1;
    if (out_valid && out_ready) begin
      if (out_data !== expected) $fatal(1, "read %0d, expected %0d", out_data, expected);
      expected <= expected + 1;
    end
    full <= full + 32'(!in_ready);
    empty <= empty + 32'(!out_valid);
  end
  initial begin
    repeat (3) @(negedge clk);
    rst_n = 1;
    for (int i = 0; i < 6000; i++) begin
      // Change the balance between the two sides so that full and empty both happen.
      in_valid = $urandom % 8 < ((i / 500) % 2 == 0 ? 7 : 2);
      out_ready = $urandom % 8 < ((i / 500) % 2 == 0 ? 2 : 7);
      @(negedge clk);
    end
    if (full < 100 || empty < 100) $fatal(1, "corner cases were not reached");
    $display("PASS %0d words, full %0d cycles, empty %0d cycles", expected, full, empty);
    $finish;
  end
endmodule
