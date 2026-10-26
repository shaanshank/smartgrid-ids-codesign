#!/usr/bin/env python3

from mininet.net import Mininet
from mininet.node import Controller, OVSKernelSwitch
from mininet.cli import CLI
from mininet.log import setLogLevel, info

def create_grid_network():
    net = Mininet(controller=Controller, switch=OVSKernelSwitch)

    info('*** Adding Controller\n')
    net.addController('c0')

    info('*** Adding Core and Substation Switches\n')
    s_core = net.addSwitch('s1')
    s_sub1 = net.addSwitch('s2')
    s_sub2 = net.addSwitch('s3')

    info('*** Adding Control Center SCADA Master\n')
    h_master = net.addHost('h1', ip='192.168.1.10/24')

    info('*** Adding Substation Outstation Hosts (RTU/IED)\n')
    h_rtu1 = net.addHost('h2', ip='192.168.1.20/24')
    h_rtu2 = net.addHost('h3', ip='192.168.1.30/24')

    info('*** Adding Out-of-Band perfSONAR Probes\n')
    h_probe1 = net.addHost('h4', ip='192.168.1.40/24')
    h_probe2 = net.addHost('h5', ip='192.168.1.50/24')

    info('*** Adding Attacker Host\n')
    h_attacker = net.addHost('h6', ip='192.168.1.99/24')

    info('*** Linking Network Components\n')
    net.addLink(s_core, s_sub1)
    net.addLink(s_core, s_sub2)
    net.addLink(h_master, s_core)
    net.addLink(h_rtu1, s_sub1)
    net.addLink(h_rtu2, s_sub2)
    net.addLink(h_probe1, s_sub1)
    net.addLink(h_probe2, s_core)
    net.addLink(h_attacker, s_sub2)

    info('*** Starting Network\n')
    net.start()

    info('*** Verifying Connectivity Between Probes\n')
    result = h_probe1.cmd('ping -c 3 192.168.1.50')
    print(result)

    info('*** Entering Interactive Mininet CLI\n')
    CLI(net)
    
    info('*** Stopping Network\n')
    net.stop()

if __name__ == '__main__':
    setLogLevel('info')
    create_grid_network()
