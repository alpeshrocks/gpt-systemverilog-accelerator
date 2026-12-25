// Reads "acc mult shift sat" lines, writes one result per line in the same order.
module tb_requant;
  logic clk = 0, rst_n = 0, in_valid = 0, out_valid;
  logic signed [31:0] in_acc;
  logic [15:0] in_mult;
  logic [5:0] in_shift;
  logic [1:0] in_sat;
  logic [12:0] in_tag = 0, out_tag, expected = 0;
  logic signed [15:0] out_data;
  requant dut (.*);
  always #5 clk = ~clk;

  int in_file, out_file, fields;
  string in_name, out_name;
  always @(posedge clk) if (rst_n && out_valid) begin
    if (out_tag !== expected) $fatal(1, "tag %0d, expected %0d", out_tag, expected);
    expected <= expected + 1;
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
      fields = $fscanf(in_file, "%d %d %d %d", in_acc, in_mult, in_shift, in_sat);
      if (fields != 4) break;
      in_valid = 1;
      @(negedge clk);
      in_tag = in_tag + 1;
    end
    in_valid = 0;
    repeat (8) @(negedge clk);
    $finish;
  end
endmodule
