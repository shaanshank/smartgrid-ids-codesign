`timescale 1ns / 1ps

module tb_dnp3_parser;

    reg         clk;
    reg         reset_n;
    reg  [63:0] s_axis_tdata;
    reg         s_axis_tvalid;
    reg         s_axis_tlast;
    wire        drop_packet;
    wire        forward_packet;
    wire [31:0] parse_latency_cycles;

    dnp3_parser uut (
        .clk(clk),
        .reset_n(reset_n),
        .s_axis_tdata(s_axis_tdata),
        .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tlast(s_axis_tlast),
        .drop_packet(drop_packet),
        .forward_packet(forward_packet),
        .parse_latency_cycles(parse_latency_cycles)
    );

    // 100 MHz clock (10 ns clock period)
    always #5 clk = ~clk;

    initial begin
        $dumpfile("hardware/sim/dnp3_parser.vcd");
        $dumpvars(0, tb_dnp3_parser);

        clk           = 0;
        reset_n       = 0;
        s_axis_tdata  = 64'd0;
        s_axis_tvalid = 0;
        s_axis_tlast  = 0;

        #20;
        reset_n = 1;
        #10;

        // Test 1: Legitimate Read Frame (Function Code 0x01)
        $display("[SIM] Testing Legitimate DNP3 Read Packet...");
        s_axis_tdata  = {16'h0564, 16'h0005, 8'h01, 8'h01, 16'hAAAA};
        s_axis_tvalid = 1;
        s_axis_tlast  = 1;
        #10;
        s_axis_tvalid = 0;
        s_axis_tlast  = 0;
        #40;
        $display("  -> Verdict: Forward=%b, Drop=%b, Cycles=%0d, Latency=%0d ns", 
                 forward_packet, drop_packet, parse_latency_cycles, parse_latency_cycles * 10);

        // Test 2: Malicious Cold Restart Frame (Function Code 0x0D)
        $display("[SIM] Testing Unauthorized DNP3 Cold Restart Attack...");
        s_axis_tdata  = {16'h0564, 16'h0005, 8'h01, 8'h0D, 16'hBBBB};
        s_axis_tvalid = 1;
        s_axis_tlast  = 1;
        #10;
        s_axis_tvalid = 0;
        s_axis_tlast  = 0;
        #40;
        $display("  -> Verdict: Forward=%b, Drop=%b, Cycles=%0d, Latency=%0d ns", 
                 forward_packet, drop_packet, parse_latency_cycles, parse_latency_cycles * 10);

        #50;
        $finish;
    end

endmodule
