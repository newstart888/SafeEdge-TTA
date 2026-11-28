`timescale 1ns/1ps
module tb;
    reg clk=0, clear=0, start=0;
    reg [127:0] fit,holdout,lower,upper;
    wire [127:0] live,candidate;
    wire done;
    wire [1:0] choice;
    txn_guard dut(.*);
    always #5 clk=~clk;
    integer fd,n,got,decision,cycle;
    reg [127:0] expect_candidate,expect_live,previous;
    string path;
    initial begin
        if ($test$plusargs("REAL")) path="../../reports/xsim_real.txt";
        else path="../../reports/xsim_stress.txt";
        fd=$fopen(path,"r");
        if (!fd) $fatal(1,"Missing input");
        @(negedge clk); clear=1; @(negedge clk); clear=0; n=0;
        while (!$feof(fd)) begin
            got=$fscanf(fd,"%h %h %h %h %h %d %h",lower,upper,fit,holdout,expect_candidate,decision,expect_live);
            if (got==7) begin
                previous=live;
                start=1; @(negedge clk); start=0;
                for (cycle=1;cycle<=73;cycle=cycle+1) begin
                    @(negedge clk);
                    if (cycle<73 && (done || live!==previous)) $fatal(1,"non-atomic update row %d",n);
                end
                if (!done || choice!==decision[1:0] || candidate!==expect_candidate || live!==expect_live)
                    $fatal(1,"mismatch row %0d",n);
                n=n+1;
            end else if (got!=0 && got!=-1) $fatal(1,"bad vector row");
        end
        if (n<156) $fatal(1,"incomplete vectors");
        $display("CERTIFICATE_XSIM_PASS transactions=%0d cycles=73",n);
        $finish;
    end
endmodule
