# Kali Linux VirtualBox Lab Demo Guide

**Project:** AI-Based Network Intrusion Detection and Security Monitoring System
**Course:** Information Security — Teacher: Muhammad Saddam
**Group:** Daniyal Saeed (SAP ID 53937) and Daniyal Asghar (SAP ID 53731)

This guide sets up a safe, isolated security lab: the **Windows host** runs the
AI model and Streamlit dashboard, and the **Kali Linux VirtualBox VM** is used
to generate and capture test network traffic (normal traffic and
port-scan-type activity) inside your own lab only.

---

## 1. Ethics and safety — read first

- Only scan, probe or capture traffic on systems **you own** or have
  **written permission** to test. In this project that means your own Windows
  host and your own virtual machines.
- Never port-scan the university network, a classmate's laptop, or any
  internet host for this project. Unauthorised scanning can violate
  university policy and the law.
- Keep the lab on a **Host-only** network (Section 2) so the test traffic
  cannot reach the internet or other people's devices.
- The goal is defensive: observe what scanning traffic looks like, capture
  it, and explain how an intrusion detection system flags it.

## 2. VirtualBox network setup (host-only lab)

1. Open **VirtualBox** on the Windows host.
2. Select the Kali VM → **Settings → Network → Adapter 1**.
3. Set **Attached to: Host-only Adapter** (create one under
   *File → Tools → Network Manager* if none exists). Keep the default
   address range, for example `192.168.56.0/24`.
4. Start the Kali VM and log in.
5. In Kali, open a terminal and check the lab IP address:

   ```bash
   ip a
   ```

   Note the address on the host-only interface (for example
   `192.168.56.101`). The Windows host is usually `192.168.56.1` on this
   network.
6. Confirm the lab link works (this is normal traffic):

   ```bash
   ping -c 4 192.168.56.1
   ```

   Replace the address with your actual host-only host address if it differs.

> Tip: If you also need internet inside Kali for updates, add a second
> adapter set to **NAT**. Do all lab testing on the host-only adapter only.

## 3. Generate normal traffic

From Kali, produce ordinary traffic towards your own host:

```bash
ping -c 10 192.168.56.1
```

If the dashboard is running on the Windows host
(`streamlit run app.py`), you can also open it from the Kali browser at
`http://192.168.56.1:8501` **only if** Streamlit is started with
`streamlit run app.py --server.address 0.0.0.0`. For the viva, running the
dashboard on Windows and opening `http://localhost:8501` there is simpler
and safer.

## 4. Generate port-scan-type traffic (your own lab only)

A port scan is the classic **Probe** attack category in this project: the
attacker checks which ports/services are open before choosing an exploit.
From Kali, scan **only your own Windows host's host-only address**:

```bash
nmap -sV 192.168.56.1
```

- `-sV` asks nmap to identify the services behind open ports.
- Watch how many connection attempts this creates compared with a single
  ping. That burst of short connections to many ports is exactly the
  pattern the Probe class in the dataset represents (features such as
  `count`, `srv_count`, `same_srv_rate` and `dst_host_srv_count` change
  sharply during a scan).

Do not add aggressive timing or denial-of-service options. A plain service
scan of your own host is enough for the demonstration.

## 5. Capture the traffic with tcpdump / Wireshark

### Option A — tcpdump (terminal)

In Kali, start a capture on the host-only interface (check the interface
name with `ip a`, commonly `eth0`):

```bash
sudo tcpdump -i eth0 -w ~/lab_capture.pcap
```

In a second terminal, repeat the ping and the nmap scan from Sections 3–4,
then stop the capture with **Ctrl+C**. Review what was captured:

```bash
tcpdump -r ~/lab_capture.pcap | head -50
```

### Option B — Wireshark (graphical)

1. Launch **Wireshark** in Kali and select the host-only interface.
2. Start the capture, repeat the ping and nmap scan, then stop it.
3. Use display filters to inspect the traffic, for example:
   - `icmp` — the ping (normal) traffic
   - `tcp.flags.syn == 1 && tcp.flags.ack == 0` — the many connection
     attempts created by the port scan
4. Save the capture with **File → Save As** as `lab_capture.pcap`.

Screenshots of the capture (normal ICMP traffic vs. the burst of TCP SYN
packets during the scan) make strong evidence for the report and viva.

## 6. How the lab connects to the AI model — honest limitation

The trained model expects the **41 NSL-KDD connection features** in
`sample_traffic.csv` (duration, protocol, service, byte counts, error
rates, two-second traffic statistics, host statistics, and so on). A raw
`.pcap` file from Wireshark/tcpdump is packet-level data and does **not**
directly match that schema: features such as `serror_rate`,
`dst_host_same_srv_rate` or `num_failed_logins` are computed over
connection windows and application behaviour, not single packets.

Therefore this project does **not** claim that a pcap file can be uploaded
to the dashboard for prediction. The reliable viva demonstration is:

1. **Kali lab (qualitative):** show normal traffic vs. port-scan traffic in
   Wireshark/tcpdump and explain which connection features such a scan
   changes.
2. **Dashboard (quantitative):** upload `sample_traffic.csv` (real held-out
   NSL-KDD test connections) or run the simulated live monitoring batch,
   and show the model classifying Normal / DoS / Probe / R2L / U2R
   connections with confidence scores and alerts.

Converting live captures into the 41-feature format (a flow exporter such
as Zeek or CICFlowMeter plus a feature-mapping layer) is listed as future
work in the report.

## 7. Viva demo checklist

- [ ] Windows: dashboard running at `http://localhost:8501`
- [ ] Dashboard: sample KPIs visible; simulated batch run; alerts logged
- [ ] Dashboard: `sample_traffic.csv` uploaded; predictions downloaded
- [ ] Kali VM: host-only network confirmed (`ip a`, ping to host works)
- [ ] Kali: `nmap -sV <host-only host IP>` shown against own host only
- [ ] Wireshark/tcpdump capture shown: ICMP vs. TCP SYN burst
- [ ] Explain the pcap-to-features limitation and the future-work fix
