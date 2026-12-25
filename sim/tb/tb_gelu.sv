// Reads "value shift" lines, writes one GELU result per line.
module tb_gelu;
  logic clk = 0, rst_n = 0, in_valid = 0, out_valid;
  logic signed [15:0] in_data, out_data;
  logic [12:0] in_tag = 0, out_tag;
  logic [2:0] out_shift = 0, next_shift;
  gelu_unit dut (.*);
  always #5 clk = ~clk;

  int in_file, out_file, fields;
  string in_name, out_name;
  always @(posedge clk) if (rst_n && out_valid) $fdisplay(out_file, "%0d", out_data);
  initial begin
    void'($value$plusargs("in=%s", in_name));
    void'($value$plusargs("out=%s", out_name));
    in_file = $fopen(in_name, "r");
    out_file = $fopen(out_name, "w");
    repeat (3) @(negedge clk);
    rst_n = 1;
    forever begin
      fields = $fscanf(in_file, "%d %d", in_data, next_shift);
      if (fields != 2) break;
      // The shift is an instruction field: it only changes while the unit is empty.
      if (next_shift != out_shift) begin
        in_valid = 0;
        repeat (4) @(negedge clk);
        out_shift = next_shift;
      end
      in_valid = 1;
      @(negedge clk);
    end
    in_valid = 0;
    repeat (6) @(negedge clk);
    $finish;
  end
endmodule
