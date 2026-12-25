// Weight memory for simulation: a burst port that behaves like DRAM behind a controller.
//   latency            cycles from accepting a burst to its first word
//   gap                idle cycles after every word, to model a narrower memory
//   refresh_interval   every so many cycles the memory goes silent ...
//   refresh_length     ... for this long (0 switches refresh off)
// Up to four bursts may wait in the queue; their latencies overlap, as in a controller
// that accepts several outstanding reads. Not synthesisable and not meant to be.
module wmem_model #(
    parameter int N     = 16,
    parameter int DEPTH = 1024
) (
    input  logic           clk,
    input  logic           rst_n,
    input  logic           load_we,
    input  logic [19:0]    load_addr,
    input  logic [N*8-1:0] load_data,
    input  logic [15:0]    latency,
    input  logic [7:0]     gap,
    input  logic [15:0]    refresh_interval,
    input  logic [15:0]    refresh_length,
    input  logic           req_valid,
    output logic           req_ready,
    input  logic [19:0]    req_addr,
    input  logic [19:0]    req_len,
    output logic           rsp_valid,
    input  logic           rsp_ready,
    output logic [N*8-1:0] rsp_data
);
  logic [N*8-1:0] mem[0:DEPTH-1];

  logic [19:0] q_addr[0:3], q_len[0:3];
  logic [31:0] q_ready_at[0:3];
  logic [2:0] wptr, rptr;
  logic [31:0] now;
  logic [15:0] refresh_count;
  logic [7:0] gap_count;
  logic [19:0] offset;
  logic refreshing, can_send;
  logic [1:0] head;

  assign head = rptr[1:0];
  assign req_ready = (wptr - rptr) != 3'd4;
  assign refreshing = refresh_length != 0 && refresh_count < refresh_length;
  assign can_send = wptr != rptr && now >= q_ready_at[head] && gap_count == 0 && !refreshing
                    && (!rsp_valid || rsp_ready);

  always_ff @(posedge clk) begin
    if (load_we) mem[load_addr[$clog2(DEPTH)-1:0]] <= load_data;
    now <= now + 1;
    refresh_count <= (refresh_count + 16'd1 >= refresh_interval) ? '0 : refresh_count + 16'd1;
    if (gap_count != 0) gap_count <= gap_count - 8'd1;
    if (req_valid && req_ready) begin
      q_addr[wptr[1:0]] <= req_addr;
      q_len[wptr[1:0]] <= req_len;
      q_ready_at[wptr[1:0]] <= now + 32'(latency);
      wptr <= wptr + 3'd1;
    end
    if (rsp_ready) rsp_valid <= 1'b0;
    if (can_send) begin
      rsp_valid <= 1'b1;
      rsp_data <= mem[$clog2(DEPTH)'(q_addr[head] + offset)];
      gap_count <= gap;
      if (offset + 20'd1 == q_len[head]) begin
        offset <= '0;
        rptr <= rptr + 3'd1;
      end else offset <= offset + 20'd1;
    end
    if (!rst_n) begin
      {wptr, rptr} <= '0;
      now <= '0;
      refresh_count <= refresh_length;
      gap_count <= '0;
      offset <= '0;
      rsp_valid <= 1'b0;
    end
  end
endmodule
