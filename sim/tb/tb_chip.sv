// The whole chip in a four-state simulator. Unknown bits in any logit stop the run, so
// this catches registers or memory words that are used before they are written.
module tb_chip;
  localparam int N = 16, WMEM_DEPTH = 16384, PROG_DEPTH = 32;
  logic clk = 0, rst_n = 0, load_we = 0, prog_we = 0, start = 0, want_logits = 1, prefetch = 1;
  logic [19:0] load_addr;
  logic [N*8-1:0] load_data, image[0:WMEM_DEPTH-1];
  logic [159:0] prog_data, instructions[0:PROG_DEPTH-1];
  logic [4:0] prog_addr, stat_pc;
  logic [15:0] latency = 20, refresh_interval = 300, refresh_length = 12;
  logic [7:0] gap = 0;
  logic [31:0] epsilon;
  logic [12:0] token, logit_index, best_token;
  logic [5:0] position;
  logic busy, done, logit_valid, stat_active, stat_array_busy, stat_stall_memory, stat_stall_drain;
  logic signed [15:0] logit_data;
  chip_sim #(.N(N), .PROG_DEPTH(PROG_DEPTH), .WMEM_DEPTH(WMEM_DEPTH)) dut (.*);
  always #5 clk = ~clk;

  int in_file, out_file, fields, beats;
  string folder;
  always @(posedge clk) if (logit_valid) begin
    if ($isunknown(logit_data)) $fatal(1, "unknown bits in logit %0d", logit_index);
    $fdisplay(out_file, "%0d", logit_data);
  end
  initial begin
    void'($value$plusargs("folder=%s", folder));
    $readmemh({folder, "/weights.hex"}, image);
    $readmemh({folder, "/program.hex"}, instructions);
    in_file = $fopen({folder, "/tokens.txt"}, "r");
    out_file = $fopen({folder, "/logits.txt"}, "w");
    fields = $fscanf(in_file, "%d %d", beats, epsilon);
    load_we = 1;
    for (int a = 0; a < beats; a++) begin
      {load_addr, load_data} = {20'(a), image[a]};
      @(negedge clk);
    end
    load_we = 0;
    prog_we = 1;
    for (int a = 0; a < PROG_DEPTH; a++) begin
      {prog_addr, prog_data} = {5'(a), instructions[a]};
      @(negedge clk);
    end
    prog_we = 0;
    repeat (3) @(negedge clk);
    rst_n = 1;
    @(negedge clk);
    position = 0;
    forever begin
      fields = $fscanf(in_file, "%d", token);
      if (fields != 1) break;
      start = 1;
      @(negedge clk);
      start = 0;
      while (!done) @(negedge clk);
      @(negedge clk);
      position = position + 1;
    end
    $finish;
  end
endmodule
