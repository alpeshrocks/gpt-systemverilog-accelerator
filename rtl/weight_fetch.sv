// Walks the program ahead of the array and requests every weight burst in order.
// Because the order of use is fixed by the program, the memory can be kept busy while
// earlier instructions still run, which hides its latency. With `prefetch` low a burst is
// requested only once its instruction has started; the difference is measured.
module weight_fetch #(
    parameter int N    = 16,
    parameter int PCW  = 8,
    parameter int TOKW = 13
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            start,
    input  logic            prefetch,
    input  logic            want_logits,
    input  logic [TOKW-1:0] token,
    input  logic            exec_active,  // the instruction at exec_pc is running
    input  logic [PCW-1:0]  exec_pc,
    output logic [PCW-1:0]  pc,
    input  logic [3:0]      f_op,         // fields of the instruction at pc
    input  logic [10:0]     f_cols,
    input  logic [19:0]     f_waddr,
    input  logic [19:0]     f_wlen,
    output logic            req_valid,
    input  logic            req_ready,
    output logic [19:0]     req_addr,
    output logic [19:0]     req_len
);
  typedef enum logic [2:0] {IDLE, READ, DECODE, ROW, REQUEST, REQUEST2} state_e;
  state_e state;
  logic [19:0] row_base, stride;
  logic [TOKW-1:0] tile;
  logic allowed, second;

  assign allowed = prefetch || (exec_active && exec_pc == pc);
  assign req_valid = (state == REQUEST || state == REQUEST2) && allowed;

  // An embedding row is one lane of an output-matrix tile. Its scale is stored after the
  // tile, so two bursts are needed: first the scale beats, then the weights. The address of
  // the tile, tile * (cols + 3), comes from shift and add; it is needed once per token.
  always_ff @(posedge clk) begin
    case (state)
      READ: state <= DECODE;
      DECODE: begin
        req_addr <= f_waddr;
        req_len  <= f_wlen;
        row_base <= f_waddr;
        stride   <= 20'(f_cols + 11'd3);
        tile     <= token >> $clog2(N);
        second   <= 1'b0;
        if (f_op == gc_pkg::OP_END || (f_op == gc_pkg::OP_GATE && !want_logits)) state <= IDLE;
        else if (f_op == gc_pkg::OP_EMBED) state <= ROW;
        else if (f_wlen != 0) state <= REQUEST;
        else begin
          pc <= pc + 1'b1;
          state <= READ;
        end
      end
      ROW:
      if (tile != 0) begin
        if (tile[0]) row_base <= row_base + stride;
        stride <= stride << 1;
        tile   <= tile >> 1;
      end else begin
        req_addr <= row_base + 20'(f_cols);
        req_len  <= 20'd3;
        second   <= 1'b1;
        state    <= REQUEST;
      end
      REQUEST, REQUEST2:
      if (req_valid && req_ready) begin
        if (second) begin
          req_addr <= row_base;
          req_len  <= 20'(f_cols);
          second   <= 1'b0;
          state    <= REQUEST2;
        end else begin
          pc <= pc + 1'b1;
          state <= READ;
        end
      end
      default: ;
    endcase
    if (start) begin
      pc <= '0;
      state <= READ;
    end
    if (!rst_n) begin
      state <= IDLE;
      pc <= '0;
    end
  end
endmodule
