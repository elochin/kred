/*
 * Copyright (c) 2026 Kohonen-RED ns-3 port
 *
 * SPDX-License-Identifier: GPL-2.0-only
 */

#include "kred-helper.h"

#include "ns3/kred-queue-disc.h"
#include "ns3/traffic-control-layer.h"

namespace ns3
{

KredHelper::KredHelper()
{
    m_factory.SetTypeId("ns3::KredQueueDisc");
}

void
KredHelper::SetAttribute(const std::string& name, const AttributeValue& value)
{
    m_factory.Set(name, value);
}

QueueDiscContainer
KredHelper::Install(NetDeviceContainer c)
{
    QueueDiscContainer retval;
    for (auto i = c.Begin(); i != c.End(); ++i)
    {
        retval.Add(Install(*i));
    }
    return retval;
}

QueueDiscContainer
KredHelper::Install(Ptr<NetDevice> device)
{
    Ptr<Node> node = device->GetNode();
    Ptr<TrafficControlLayer> tc = node->GetObject<TrafficControlLayer>();
    NS_ASSERT(tc);
    QueueDiscContainer retval;
    Ptr<KredQueueDisc> qd = m_factory.Create<KredQueueDisc>();
    tc->SetRootQueueDiscOnDevice(device, qd);
    retval.Add(qd);
    return retval;
}

int64_t
KredHelper::AssignStreams(QueueDiscContainer qds, int64_t stream)
{
    int64_t current = stream;
    for (auto i = qds.Begin(); i != qds.End(); ++i)
    {
        Ptr<KredQueueDisc> kred = (*i)->GetObject<KredQueueDisc>();
        if (kred)
        {
            current += kred->AssignStreams(current);
        }
    }
    return current - stream;
}

} // namespace ns3
