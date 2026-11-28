set base [file dirname [file dirname [file normalize [info script]]]]
set out [file join $base reports route]
file mkdir $out
set_param general.maxThreads 4
read_verilog -sv [file join $base src txn_guard.sv]
synth_design -top txn_guard -part xcvu9p-flga2104-2L-e -mode out_of_context
create_clock -name clk -period 10.0 [get_ports clk]
set di [get_ports -filter {DIRECTION == IN && NAME != clk}]
set do [get_ports -filter {DIRECTION == OUT}]
set_input_delay -clock clk -max 1.0 $di
set_input_delay -clock clk -min 0.25 $di
set_output_delay -clock clk -max 1.0 $do
set_output_delay -clock clk -min 0.0 $do
opt_design
place_design
route_design
phys_opt_design -aggressive_hold_fix
report_utilization -file [file join $out utilization.rpt]
report_route_status -file [file join $out route_status.rpt]
report_timing_summary -report_unconstrained -file [file join $out timing.rpt]
report_drc -file [file join $out drc.rpt]
set ws [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
set wh [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
puts "SAFEEDGE_ROUTE setup=$ws hold=$wh"
if {$ws<0 || $wh<0} {error "Timing violation"}
