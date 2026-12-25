// Each line: epsilon, length, then the vector. Writes "exponent products...".
module tb_rms;
  logic clk = 0, rst_n = 0, clear = 0, in_valid = 0, in_last = 0, out_valid;
  logic signed [15:0] in_data;
  logic [31:0] epsilon;
  logic [4:0] exponent;
  logic signed [31:0] product;
  rms_unit dut (.*);
  always #5 clk = ~clk;

  int in_file, out_file, fields, length;
  string in_name, out_name;
  logic signed [15:0] x[0:255];
  initial begin
    void'($value$plusargs("in=%s", in_name));
    void'($value$plusargs("out=%s", out_name));
    in_file = $fopen(in_name, "r");
    out_file = $fopen(out_name, "w");
    repeat (3) @(negedge clk);
    rst_n = 1;
    forever begin
      fields = $fscanf(in_file, "%d %d", epsilon, length);
      if (fields != 2) break;
      clear = 1;
      @(negedge clk);
      clear = 0;
      for (int i = 0; i < length; i++) begin
        fields = $fscanf(in_file, "%d", x[i]);
        in_data = x[i];
        in_valid = 1;
        in_last = i == length - 1;
        @(negedge clk);
      end
      {in_valid, in_last} = 0;
      while (!out_valid) @(negedge clk);
      $fwrite(out_file, "%0d", exponent);
      for (int i = 0; i < length; i++) begin
        in_data = x[i];
        @(negedge clk);
        $fwrite(out_file, " %0d", product);
      end
      $fdisplay(out_file);
    end
    $finish;
  end
endmodule
