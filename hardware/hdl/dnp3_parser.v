`timescale 1ns / 1ps

module dnp3_parser (
    input  wire        clk,
    input  wire        reset_n,
    input  wire [63:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    input  wire        s_axis_tlast,
    output reg         drop_packet,
    output reg         forward_packet,
    output reg [31:0]  parse_latency_cycles
);

    localparam IDLE         = 3'b000;
    localparam CHECK_START  = 3'b001;
    localparam PARSE_HEADER = 3'b010;
    localparam INSPECT_CMD  = 3'b011;
    localparam DECISION     = 3'b100;

    reg [2:0]  state;
    reg [31:0] cycle_counter;

    localparam DNP3_START_BYTES = 16'h0564;
    localparam CMD_COLD_RESTART = 8'h0D;

    always @(posedge clk or negedge reset_n) begin
        if (!reset_n) begin
            state                <= IDLE;
            drop_packet          <= 1'b0;
            forward_packet       <= 1'b0;
            parse_latency_cycles <= 32'd0;
            cycle_counter        <= 32'd0;
        end else begin
            case (state)
                IDLE: begin
                    drop_packet    <= 1'b0;
                    forward_packet <= 1'b0;
                    cycle_counter  <= 32'd0;
                    if (s_axis_tvalid) begin
                        state         <= CHECK_START;
                        cycle_counter <= cycle_counter + 1;
                    end
                end

                CHECK_START: begin
                    cycle_counter <= cycle_counter + 1;
                    if (s_axis_tdata[63:48] == DNP3_START_BYTES) begin
                        state <= PARSE_HEADER;
                    end else begin
                        state       <= DECISION;
                        drop_packet <= 1'b1;
                    end
                end

                PARSE_HEADER: begin
                    cycle_counter <= cycle_counter + 1;
                    state         <= INSPECT_CMD;
                end

                INSPECT_CMD: begin
                    cycle_counter <= cycle_counter + 1;
                    if (s_axis_tdata[31:24] == CMD_COLD_RESTART) begin
                        drop_packet    <= 1'b1;
                        forward_packet <= 1'b0;
                    end else begin
                        drop_packet    <= 1'b0;
                        forward_packet <= 1'b1;
                    end
                    state <= DECISION;
                end

                DECISION: begin
                    parse_latency_cycles <= cycle_counter;
                    if (s_axis_tlast) begin
                        state <= IDLE;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
