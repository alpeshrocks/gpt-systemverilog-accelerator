// Instruction format and format constants shared by the whole core.
// The assembler in src/gptchip/assemble.py packs the same fields in the same order.
package gc_pkg;

  localparam int COS_FRACTION = 14;  // sine and cosine are Q1.14
  localparam int INSTR_W = 160;

  typedef enum logic [3:0] {
    OP_END    = 4'd0,  // token finished
    OP_EMBED  = 4'd1,  // residual = embedding row of the input token
    OP_NORM   = 4'd2,  // vbuf[dst] = rmsnorm(residual)
    OP_MATMUL = 4'd3,  // W * vbuf[src], destination chosen by post and dst_sel
    OP_SCORE  = 4'd4,  // one head: query against all cached keys
    OP_WSUM   = 4'd5,  // one head: softmax-weighted sum of cached values
    OP_GATE   = 4'd6   // stop here unless logits were requested
  } op_e;

  typedef enum logic [1:0] {
    POST_NONE = 2'd0,
    POST_ADD  = 2'd1,  // add to the residual stream
    POST_GELU = 2'd2,
    POST_ROPE = 2'd3   // rotate channel pairs by the token position
  } post_e;

  typedef enum logic [1:0] {
    DST_VBUF  = 2'd0,
    DST_KEY   = 2'd1,
    DST_VALUE = 2'd2,
    DST_LOGIT = 2'd3
  } dst_e;

  typedef enum logic [1:0] {
    SAT_8   = 2'd0,
    SAT_ACT = 2'd1,
    SAT_16  = 2'd2
  } sat_e;

  typedef struct packed {
    logic [5:0]         spare;
    op_e                op;
    post_e              post;
    dst_e               dst_sel;
    sat_e               sat;
    logic [11:0]        src;
    logic [11:0]        dst;
    logic [12:0]        rows;
    logic [10:0]        cols;
    logic [19:0]        waddr;   // first weight beat
    logic [19:0]        wlen;    // weight beats of the whole instruction
    logic [17:0]        kvbase;  // first key-value word of the layer
    logic [9:0]         head;    // first channel of the head
    logic [15:0]        mult;
    logic [5:0]         shift;
    logic signed [5:0]  shift2;  // embedding, GELU or attention output shift
  } instr_t;

endpackage
