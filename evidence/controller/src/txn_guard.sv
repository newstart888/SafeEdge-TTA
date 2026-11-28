// One atomic rank-eight transaction on Q3.12 coordinates.
// The clipped candidate is compared against the held-out coordinates before publication.
module txn_guard (
    input logic clk, clear, start,
    input logic [127:0] fit, holdout, lower, upper,
    output logic [127:0] live, candidate,
    output logic done,
    output logic [1:0] choice
);
    typedef enum logic [2:0] {IDLE, DIFF, SQUARE, ACCUM, AUDIT} phase_t;
    phase_t phase;
    logic [127:0] f, h;
    logic [2:0] coord;
    logic [1:0] state_ix;
    logic signed [16:0] difference;
    logic [33:0] square;
    // Eight differences up to 65535 yield a sum strictly below 2^35.
    logic [34:0] cost_live, cost_zero, cost_new;

    wire signed [15:0] a = live[coord*16 +: 16];
    wire signed [15:0] b = f[coord*16 +: 16];
    wire signed [15:0] z = h[coord*16 +: 16];
    wire signed [16:0] pair_sum = {a[15],a} + {b[15],b};
    wire signed [16:0] half_floor = pair_sum >>> 1;
    wire signed [15:0] rounded = half_floor[15:0] + (pair_sum[0] & half_floor[0]);
    wire signed [15:0] lo = lower[coord*16 +: 16];
    wire signed [15:0] hi = upper[coord*16 +: 16];
    wire signed [15:0] clipped = rounded < lo ? lo : (rounded > hi ? hi : rounded);
    wire signed [15:0] value = (state_ix == 0) ? a :
                                (state_ix == 1) ? 16'sd0 : clipped;

    always_ff @(posedge clk) begin
        done <= 0;
        if (clear) begin
            live <= 0;
            candidate <= 0;
            choice <= 0;
            phase <= IDLE;
        end else case (phase)
            IDLE: if (start) begin
                f <= fit;
                h <= holdout;
                coord <= 0;
                state_ix <= 0;
                cost_live <= 0;
                cost_zero <= 0;
                cost_new <= 0;
                phase <= DIFF;
            end
            DIFF: begin
                difference <= {z[15],z} - {value[15],value};
                if (state_ix == 2)
                    candidate[coord*16 +: 16] <= clipped;
                phase <= SQUARE;
            end
            SQUARE: begin
                square <= difference * difference;
                phase <= ACCUM;
            end
            ACCUM: begin
                case (state_ix)
                    0: cost_live <= cost_live + square;
                    1: cost_zero <= cost_zero + square;
                    2: cost_new <= cost_new + square;
                endcase
                phase <= DIFF;
                if (state_ix == 2) begin
                    state_ix <= 0;
                    coord <= coord + 1;
                    if (coord == 7) phase <= AUDIT;
                end else state_ix <= state_ix + 1;
            end
            AUDIT: begin
                if (cost_new < cost_live && cost_new < cost_zero) begin
                    live <= candidate;
                    choice <= 2;
                end else if (cost_zero < cost_live) begin
                    live <= 0;
                    choice <= 1;
                end else choice <= 0;
                done <= 1;
                phase <= IDLE;
            end
            default: phase <= IDLE;
        endcase
    end
endmodule
