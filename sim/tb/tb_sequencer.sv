// A program with a gate, run with and without logits. Checks order and stop position.
module tb_sequencer;
  localparam int PCW = 4;
  logic clk = 0, rst_n = 0, start = 0, want_logits = 0, issue, active, op_done = 0, busy, done;
  logic [PCW-1:0] fetch_pc, exec_pc;
  logic [3:0] f_op, program_mem[0:15];
  sequencer #(.PCW(PCW)) dut (.*);
  always #5 clk = ~clk;
  always_ff @(posedge clk) f_op <= program_mem[fetch_pc];

  int issued, wait_for, last_pc;
  always @(posedge clk) begin
    op_done <= 0;
    if (issue) begin
      if (active) $fatal(1, "issued while another instruction runs");
      if (f_op == 4'd6 || f_op == 4'd0) $fatal(1, "control opcode sent to the datapath");
      if (int'(fetch_pc) <= last_pc) $fatal(1, "program order broken");
      last_pc <= int'(fetch_pc);
      issued <= issued + 1;
      wait_for <= 1 + $urandom % 5;
    end else if (active && !op_done) begin
      wait_for <= wait_for - 1;
      if (wait_for == 1) op_done <= 1;
    end
  end
  task run(input logic logits, input int expected);
    issued = 0;
    last_pc = -1;
    want_logits = logits;
    start = 1;
    @(negedge clk);
    start = 0;
    while (!done) @(negedge clk);
    if (issued != expected) $fatal(1, "issued %0d, expected %0d", issued, expected);
    @(negedge clk);
    if (busy) $fatal(1, "busy after done");
  endtask
  initial begin
    for (int i = 0; i < 16; i++) program_mem[i] = 4'd0;
    {program_mem[0], program_mem[1], program_mem[2], program_mem[3]} = {4'd1, 4'd2, 4'd3, 4'd6};
    {program_mem[4], program_mem[5], program_mem[6]} = {4'd2, 4'd3, 4'd0};
    repeat (3) @(negedge clk);
    rst_n = 1;
    @(negedge clk);
    repeat (20) begin
      run(1'b0, 3);
      run(1'b1, 5);
    end
    $display("PASS 40 programs");
    $finish;
  end
endmodule
