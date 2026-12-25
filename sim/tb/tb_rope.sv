// Each line: position, to_byte, then 32 channels. Every other vector arrives with gaps,
// because the array drains in bursts and the unit must not depend on a steady stream.
module tb_rope;
  logic clk = 0, rst_n = 0, in_valid = 0, out_valid, to_byte;
  logic signed [15:0] in_data, out_data;
  logic [12:0] in_tag, out_tag;
  logic [7:0] position;
  rope_unit #(.POSW(8)) dut (.*);
  always #5 clk = ~clk;

  int in_file, out_file, fields, seed = 7, count = 0, vectors = 0;
  string in_name, out_name;
  always @(posedge clk) if (rst_n && out_valid) begin
    if (out_tag !== 13'(count % 32)) $fatal(1, "channel %0d out of order", out_tag);
    count <= count + 1;
    $fdisplay(out_file, "%0d", out_data);
  end
  initial begin
    void'($value$plusargs("in=%s", in_name));
    void'($value$plusargs("out=%s", out_name));
    in_file = $fopen(in_name, "r");
    out_file = $fopen(out_name, "w");
    repeat (3) @(negedge clk);
    rst_n = 1;
    forever begin
      fields = $fscanf(in_file, "%d %d", position, to_byte);
      if (fields != 2) break;
      for (int c = 0; c < 32; c++) begin
        fields = $fscanf(in_file, "%d", in_data);
        in_tag = 13'(c);
        in_valid = 1;
        @(negedge clk);
        in_valid = 0;
        if (vectors % 2 == 1) repeat ($urandom(seed) % 3) @(negedge clk);
        seed = seed + 1;
      end
      vectors = vectors + 1;
      repeat (12) @(negedge clk);
    end
    $finish;
  end
endmodule
