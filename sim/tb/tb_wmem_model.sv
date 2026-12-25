// The memory model itself is checked: latency, bandwidth, refresh and back-pressure.
module tb_wmem_model;
  localparam int N = 4;
  logic clk = 0, rst_n = 0, load_we = 0, req_valid = 0, req_ready, rsp_valid, rsp_ready = 1;
  logic [19:0] load_addr, req_addr, req_len;
  logic [N*8-1:0] load_data, rsp_data;
  logic [15:0] latency = 10, refresh_interval = 0, refresh_length = 0;
  logic [7:0] gap = 0;
  wmem_model #(.N(N), .DEPTH(256)) dut (.*);
  always #5 clk = ~clk;
  int cycle = 0, first_at, last_at, beats, requested_at;
  logic [31:0] expected;
  always @(posedge clk) begin
    cycle <= cycle + 1;
    if (rst_n && rsp_valid && rsp_ready) begin
      if (rsp_data !== expected) $fatal(1, "read %h, expected %h", rsp_data, expected);
      expected <= expected + 1;
      if (beats == 0) first_at <= cycle;
      last_at <= cycle;
      beats <= beats + 1;
    end
  end
  task burst(input int address, input int length, input int stall_percent);
    beats = 0;
    expected = address;
    {req_addr, req_len, req_valid} = {20'(address), 20'(length), 1'b1};
    requested_at = cycle;
    @(negedge clk);
    req_valid = 0;
    while (beats < length) begin
      rsp_ready = int'($urandom % 100) >= stall_percent;
      @(negedge clk);
    end
    rsp_ready = 1;
  endtask
  initial begin
    load_we = 1;
    for (int a = 0; a < 256; a++) begin
      {load_addr, load_data} = {20'(a), 32'(a)};
      @(negedge clk);
    end
    load_we = 0;
    repeat (2) @(negedge clk);
    rst_n = 1;
    @(negedge clk);
    burst(5, 100, 0);
    if (first_at - requested_at != 11) $fatal(1, "latency %0d", first_at - requested_at);
    if (last_at - first_at != 99) $fatal(1, "not one word per cycle: %0d", last_at - first_at);
    gap = 3;
    burst(9, 50, 0);
    if (last_at - first_at != 49 * 4) $fatal(1, "gap ignored: %0d", last_at - first_at);
    gap = 0;
    burst(0, 200, 60);
    {refresh_interval, refresh_length} = {16'd50, 16'd10};
    burst(0, 200, 0);
    if (last_at - first_at < 199 + 30) $fatal(1, "refresh ignored: %0d", last_at - first_at);
    $display("PASS 4 bursts");
    $finish;
  end
endmodule
