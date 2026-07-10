# Network Operations Strategy Memo

**To:** Head of Network Operations  
**Subject:** Graph-based ETA intelligence and priority interventions for SLA recovery

Delhivery's ETA gap is concentrated in a small number of network hubs and repeat corridors where OSRM travel time materially understates real operating time. The graph audit shows that delay is not evenly distributed across the network: a handful of high-throughput hubs create disproportionate downstream SLA exposure because they combine high centrality, heavy inbound/outbound volume, and chronic corridor delay. The recommended operating response is to shift from lane-level exception handling to a graph-led control tower model that prioritizes the hubs and corridors with the highest network-wide breach contribution.

## Top Bottleneck Hubs

The current priority watchlist is:

| Rank | Hub | SLA Breach Contribution |
|---:|---|---:|
| 1 | Gurgaon Bilaspur HB, Haryana | 10.8% |
| 2 | Bangalore Nelamangala H, Karnataka | 5.8% |
| 3 | Bhiwandi Mankoli HB, Maharashtra | 5.4% |
| 4 | Kolkata Dankuni HB, West Bengal | 3.5% |
| 5 | Hyderabad Shamshabad H, Telangana | 2.8% |

These five hubs should be treated as the first operational tier for network redesign. Gurgaon Bilaspur is the clear control point: it is both the highest centrality facility and the largest contributor to positive delay minutes. Any facility-level improvement there is likely to propagate across multiple outbound long-haul corridors.

## Corridor-Specific Interventions

1. **Gurgaon Bilaspur -> Bangalore Nelamangala:** Create a protected line-haul departure window and add a parallel high-confidence route option for peak congestion periods. This is the highest delay-contribution corridor and should be monitored as a daily SLA lane.

2. **Gurgaon Bilaspur -> Kolkata Dankuni:** Add pre-sort capacity at Gurgaon and reserve departure slots for eastbound FTL moves. The corridor shows nearly 1.9x OSRM time, indicating that route time plus origin dwell must both be attacked.

3. **Bangalore Nelamangala -> Gurgaon Bilaspur:** Use directional balancing and backhaul planning to reduce late dispatches. The reverse corridor is also chronically delayed, which suggests systemic bidirectional lane stress rather than a one-off geography issue.

4. **Gurgaon Bilaspur -> Hyderabad Shamshabad:** Introduce corridor-level ETA buffers by time of day and prioritize FTL for shipments with high SLA penalty exposure.

5. **Bhiwandi Mankoli -> Gurgaon Bilaspur / Delhi Airport:** Upgrade sort and dock scheduling discipline, especially for long-haul northbound flows. These lanes should be routed through a control-tower exception queue when forecast delay exceeds the OSRM baseline by more than 20%.

## FTL vs Carting Policy

The route-type decision model indicates that Carting remains the economical default for most short and mid-distance lanes. FTL should not be applied broadly; it should be reserved for corridors where the graph model predicts high SLA penalty risk or where the distance is long enough for FTL's per-kilometer economics to offset its fixed cost. As a rule of thumb:

- Prefer **Carting** for most sub-150 km corridors unless the source hub is a critical chokepoint and SLA penalty risk is high.
- Use **case-by-case review** for 150-300 km lanes during morning and night dispatch windows.
- Prefer **FTL** for many 300 km+ movements from high or critical graph-position hubs, especially when late-minute penalties dominate transport cost.

## Expected Business Impact

If Delhivery upgrades the top three hubs - Gurgaon Bilaspur, Bangalore Nelamangala, and Bhiwandi Mankoli - through dock capacity expansion, protected dispatch waves, and corridor-specific routing controls, a conservative planning estimate is:

- **8-10% reduction in late deliveries** across the audited network.
- **6-8% recovery of revenue-at-risk** from SLA penalties, customer credits, and churn-sensitive shipments.
- **12-15% reduction in positive delay minutes** on the highest-risk long-haul corridors.

The immediate recommendation is to launch a 60-day network recovery sprint focused on the top three hubs, with daily monitoring of the top delayed corridors and weekly recalibration of graph-enhanced ETA buffers. Success should be measured by corridor-level within-15% ETA accuracy, reduction in late-minute exposure, and observed improvement in SLA adherence on Gurgaon, Bangalore, and Bhiwandi connected lanes.
