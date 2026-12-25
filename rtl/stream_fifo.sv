// First-word-fall-through FIFO between the weight memory and the array.
// formal/stream_fifo.sby proves that no word is lost, duplicated or reordered.
module stream_fifo #(
    parameter int W = 128,
    parameter int LOG2_DEPTH = 3
) (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    output logic         in_ready,
    input  logic [W-1:0] in_data,
    output logic         out_valid,
    input  logic         out_ready,
    output logic [W-1:0] out_data
);
  logic [W-1:0] mem[0:(1<<LOG2_DEPTH)-1];
  logic [LOG2_DEPTH:0] wptr, rptr;
  logic [LOG2_DEPTH:0] count;

  assign count = wptr - rptr;
  assign in_ready = !count[LOG2_DEPTH];
  assign out_valid = count != 0;
  assign out_data = mem[rptr[LOG2_DEPTH-1:0]];

  always_ff @(posedge clk) begin
    if (in_valid && in_ready) mem[wptr[LOG2_DEPTH-1:0]] <= in_data;
    if (!rst_n) begin
      wptr <= '0;
      rptr <= '0;
    end else begin
      if (in_valid && in_ready) wptr <= wptr + 1'b1;
      if (out_valid && out_ready) rptr <= rptr + 1'b1;
    end
  end

`ifdef FORMAL
  // Follow one arbitrary word. It is picked by the solver, so whatever holds for it holds
  // for every word: it leaves after exactly the words that entered before it, unchanged.
  (* anyseq *) logic pick;
  logic following = 1'b0, past_reset = 1'b0;
  logic [W-1:0] followed;
  logic [LOG2_DEPTH:0] ahead;
  logic push, pop;
  assign push = in_valid && in_ready;
  assign pop = out_valid && out_ready;
  always_ff @(posedge clk) begin
    past_reset <= 1'b1;
    if (!rst_n) following <= 1'b0;
    else if (following) begin
      if (pop && ahead == 0) following <= 1'b0;
      else if (pop) ahead <= ahead - 1'b1;
    end else if (push && pick) begin
      following <= 1'b1;
      followed <= in_data;
      ahead <= count - (LOG2_DEPTH + 1)'(pop);
    end
  end
  logic [LOG2_DEPTH-1:0] slot;
  assign slot = rptr[LOG2_DEPTH-1:0] + ahead[LOG2_DEPTH-1:0];
  always_comb if (!past_reset) assume (!rst_n);
  always_ff @(posedge clk) begin
    if (past_reset && rst_n) begin
      assert (count <= (1 << LOG2_DEPTH));
      if (following) begin
        assert (ahead < count);           // the word is still inside: not lost
        assert (mem[slot] == followed);   // and unchanged
        if (ahead == 0) assert (out_valid && out_data == followed);
      end
      cover (following && pop && ahead == 0 && count == (1 << LOG2_DEPTH));
    end
  end
`endif
endmodule
