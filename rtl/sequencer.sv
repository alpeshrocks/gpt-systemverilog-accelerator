// Runs the program once per token: fetch, start the instruction, wait for its last write.
module sequencer #(
    parameter int PCW = 8
) (
    input  logic           clk,
    input  logic           rst_n,
    input  logic           start,
    input  logic           want_logits,
    output logic [PCW-1:0] fetch_pc,   // address for the program memory
    input  logic [3:0]     f_op,       // opcode at the previous fetch_pc
    output logic           issue,      // pulse: the fetched instruction starts now
    output logic           active,     // an instruction is running
    output logic [PCW-1:0] exec_pc,
    input  logic           op_done,
    output logic           busy,
    output logic           done        // pulse: token finished
);
  typedef enum logic [1:0] {IDLE, READ, DECODE, RUN} state_e;
  state_e state;
  logic stop, skip;

  assign stop = f_op == gc_pkg::OP_END || (f_op == gc_pkg::OP_GATE && !want_logits);
  assign skip = f_op == gc_pkg::OP_GATE && want_logits;
  assign issue = state == DECODE && !stop && !skip;
  assign active = state == RUN;
  assign busy = state != IDLE;

  // While an instruction runs, fetch_pc already points at the next one, so the program
  // memory has it ready when the current one finishes.
  always_ff @(posedge clk) begin
    done <= 1'b0;
    case (state)
      IDLE:
      if (start) begin
        fetch_pc <= '0;
        state <= READ;
      end
      READ: state <= DECODE;
      DECODE: begin
        exec_pc  <= fetch_pc;
        fetch_pc <= fetch_pc + 1'b1;
        if (stop) begin
          done  <= 1'b1;
          state <= IDLE;
        end else if (skip) state <= READ;
        else state <= RUN;
      end
      RUN: if (op_done) state <= DECODE;
    endcase
    if (!rst_n) begin
      state <= IDLE;
      done <= 1'b0;
      fetch_pc <= '0;
    end
  end
endmodule
