// Each line: terms, then per term one scalar and N bytes. Gaps are inserted at random.
module tb_mac_array;
  localparam int N = 8;
  logic clk = 0, rst_n = 0, in_valid = 0, in_first = 0, in_last = 0, out_valid;
  logic [N*8-1:0] in_a;
  logic signed [11:0] in_b;
  logic [N*32-1:0] out_acc;
  mac_array #(.N(N)) dut (.*);
  always #5 clk = ~clk;

  int in_file, out_file, fields, terms, value, seed = 3;
  string in_name, out_name;
  always @(posedge clk) if (rst_n && out_valid) begin
    for (int l = 0; l < N; l++) $fwrite(out_file, "%0d ", $signed(out_acc[l*32+:32]));
    $fdisplay(out_file);
  end
  initial begin
    void'($value$plusargs("in=%s", in_name));
    void'($value$plusargs("out=%s", out_name));
    in_file = $fopen(in_name, "r");
    out_file = $fopen(out_name, "w");
    repeat (3) @(negedge clk);
    rst_n = 1;
    forever begin
      fields = $fscanf(in_file, "%d", terms);
      if (fields != 1) break;
      for (int t = 0; t < terms; t++) begin
        fields = $fscanf(in_file, "%d", in_b);
        for (int l = 0; l < N; l++) begin
          fields = $fscanf(in_file, "%d", value);
          in_a[l*8+:8] = 8'(value);
        end
        in_valid = 1;
        in_first = t == 0;
        in_last = t == terms - 1;
        @(negedge clk);
        in_valid = 0;
        seed = seed + 1;
        if ($urandom(seed) % 4 == 0) @(negedge clk);
      end
    end
    repeat (5) @(negedge clk);
    $finish;
  end
endmodule
