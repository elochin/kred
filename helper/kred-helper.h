/*
 * Copyright (c) 2026 Kohonen-RED ns-3 port
 *
 * SPDX-License-Identifier: GPL-2.0-only
 */

#ifndef KRED_HELPER_H
#define KRED_HELPER_H

#include "ns3/attribute.h"
#include "ns3/net-device-container.h"
#include "ns3/queue-disc-container.h"
#include "ns3/traffic-control-helper.h"

#include <cstdint>
#include <string>

namespace ns3
{

/**
 * @ingroup traffic-control
 *
 * @brief Helper to configure and install ns3::KredQueueDisc via TrafficControlHelper.
 */
class KredHelper
{
  public:
    KredHelper();

    /**
     * @brief Set an attribute on the underlying KredQueueDisc.
     * @param name Attribute name.
     * @param value Attribute value.
     */
    void SetAttribute(const std::string& name, const AttributeValue& value);

    /**
     * @brief Install KredQueueDisc on every NetDevice in the container.
     * @param c Devices to configure.
     * @return Container of installed queue discs.
     */
    QueueDiscContainer Install(NetDeviceContainer c);

    /**
     * @brief Install KredQueueDisc on a single NetDevice.
     * @param device Device to configure.
     * @return Container holding the installed queue disc.
     */
    QueueDiscContainer Install(Ptr<NetDevice> device);

    /**
     * @brief Assign deterministic RNG streams to every KredQueueDisc in the container.
     * @param qds Queue disc container.
     * @param stream First stream index to use.
     * @return Total number of stream indices assigned.
     */
    static int64_t AssignStreams(QueueDiscContainer qds, int64_t stream);

  private:
    ObjectFactory m_factory;
};

} // namespace ns3

#endif // KRED_HELPER_H
