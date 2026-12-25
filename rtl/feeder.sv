// Address generator: turns one instruction into a stream of array inputs.
// It owns the three loops (tile, inner index, scale beats) and decides when to stall.
module feeder #(
    parameter int N    = 16,
    parameter int POSW = 8
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            issue,
    input  gc_pkg::instr_t  next,          // valid together with `issue`
    input  logic [POSW-1:0] position,
    input  logic            fifo_valid,
    output logic            fifo_pop,
    input  logic            root_valid,    // inverse square root is ready
    input  logic            drain_pending, // previous sums are still being read out
    output logic            run_fire,      // one array input per lane
    output logic            embed_fire,
    output logic            square_fire,
    output logic            scale_fire,
    output logic            param_we,
    output logic [1:0]      param_beat,
    output logic            first,
    output logic            last,
    output logic            last_tile,
    output logic [12:0]     tile,
    output logic [12:0]     index,
    output logic            stall_memory,
    output logic            stall_drain
);
  localparam int LN = $clog2(N);
  typedef enum logic [2:0] {IDLE, PARAM, RUN, EMBED, SQUARE, ROOT, SCALE, GAP} state_e;
  state_e state;
  gc_pkg::op_e op;
  logic [12:0] inner_last, tile_last;
  logic is_mat, needs_word, blocked;

  assign is_mat = op == gc_pkg::OP_MATMUL;
  assign last = index == inner_last;
  assign first = index == 0;
  assign last_tile = tile == tile_last;
  // The sums of the previous tile must be gone before new ones replace them.
  assign blocked = state == RUN && last && drain_pending;
  assign needs_word = state == PARAM || state == EMBED || (state == RUN && is_mat);
  assign fifo_pop = needs_word && fifo_valid && !blocked;
  assign run_fire = state == RUN && !blocked && (fifo_valid || !is_mat);
  assign embed_fire = state == EMBED && fifo_valid;
  assign square_fire = state == SQUARE;
  assign scale_fire = state == SCALE;
  assign param_we = state == PARAM && fifo_valid;
  assign stall_memory = needs_word && !fifo_valid && !blocked;
  assign stall_drain = blocked;

  always_ff @(posedge clk) begin
    case (state)
      RUN:
      if (run_fire) begin
        index <= last ? '0 : index + 1'b1;
        if (last && is_mat) state <= PARAM;
        else if (last && last_tile) state <= IDLE;
        else if (last) tile <= tile + 1'b1;
      end
      PARAM:
      if (fifo_valid) begin
        param_beat <= param_beat + 1'b1;
        if (param_beat == 2'd2) begin
          param_beat <= '0;
          tile <= tile + 1'b1;
          case (op)
            gc_pkg::OP_EMBED: state <= EMBED;
            gc_pkg::OP_NORM: state <= SCALE;
            default:
            if (last_tile) state <= IDLE;
            else state <= RUN;
          endcase
        end
      end
      EMBED:
      if (fifo_valid) begin
        index <= index + 1'b1;
        if (last) state <= IDLE;
      end
      SQUARE: begin
        index <= last ? '0 : index + 1'b1;
        if (last) state <= ROOT;
      end
      ROOT: if (root_valid) state <= PARAM;
      SCALE: begin
        index <= index + 1'b1;
        if (last) state <= IDLE;
        else if (&index[LN-1:0]) state <= GAP;
      end
      GAP: state <= PARAM;  // the last factor of the group is in use for one more cycle
      default: ;
    endcase
    if (issue) begin
      op <= next.op;
      tile <= '0;
      index <= '0;
      param_beat <= '0;
      tile_last <= (next.op == gc_pkg::OP_SCORE) ? 13'(position >> LN)
                 : (next.op == gc_pkg::OP_WSUM) ? (13'(next.cols) - 13'd1) >> LN
                 : (next.rows - 13'd1) >> LN;
      inner_last <= (next.op == gc_pkg::OP_WSUM) ? 13'(position)
                  : (next.op == gc_pkg::OP_NORM) ? next.rows - 13'd1
                  : 13'(next.cols) - 13'd1;
      case (next.op)
        gc_pkg::OP_EMBED: state <= PARAM;
        gc_pkg::OP_NORM: state <= SQUARE;
        default: state <= RUN;
      endcase
    end
    if (!rst_n) state <= IDLE;
  end
endmodule
