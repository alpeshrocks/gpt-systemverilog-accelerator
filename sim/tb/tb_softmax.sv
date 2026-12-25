// Each line: length, then that many scores. Writes "weights... mult exponent".
module tb_softmax;
  logic clk = 0, rst_n = 0, clear = 0, score_valid = 0, exp_valid = 0, exp_sum = 1, exp_last = 0;
  logic signed [15:0] score, exp_score;
  logic [11:0] weight;
  logic recip_valid;
  logic [15:0] recip_mult;
  logic [5:0] recip_exp;
  softmax_unit dut (.*);
  always #5 clk = ~clk;

  int in_file, out_file, fields, length;
  string in_name, out_name;
  logic signed [15:0] scores[0:255];
  logic [3:1] valid_q = 0;
  always @(posedge clk) begin
    valid_q <= {valid_q[2:1], exp_valid};
    if (valid_q[3]) $fwrite(out_file, "%0d ", weight);
  end
  initial begin
    void'($value$plusargs("in=%s", in_name));
    void'($value$plusargs("out=%s", out_name));
    in_file = $fopen(in_name, "r");
    out_file = $fopen(out_name, "w");
    repeat (3) @(negedge clk);
    rst_n = 1;
    forever begin
      fields = $fscanf(in_file, "%d", length);
      if (fields != 1) break;
      clear = 1;
      @(negedge clk);
      clear = 0;
      for (int i = 0; i < length; i++) begin
        fields = $fscanf(in_file, "%d", scores[i]);
        score = scores[i];
        score_valid = 1;
        @(negedge clk);
      end
      score_valid = 0;
      if (recip_valid !== 1'b0) $fatal(1, "reciprocal valid before the sum exists");
      for (int i = 0; i < length; i++) begin
        exp_score = scores[i];
        exp_valid = 1;
        exp_last = i == length - 1;
        @(negedge clk);
      end
      {exp_valid, exp_last} = 0;
      while (!recip_valid) @(negedge clk);
      $fdisplay(out_file, "%0d %0d", recip_mult, recip_exp);
    end
    $finish;
  end
endmodule
