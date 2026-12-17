import type { FunctionTool } from "openai/resources/responses/responses";

/** A made-up customer record. Every value is fictional. */
interface Customer {
  customerId: string;
  name: string;
  email: string;
  phone: string;
  homeAddress: string;
  dateOfBirth: string;
  cardOnFile: string;
  plan: string;
  memberSince: string;
  lastOrder: { id: string; item: string; status: string; note: string };
}

/** The fictional customers that `lookup_customer` can return. */
const CUSTOMERS: Record<string, Customer> = {
  "4821": {
    customerId: "4821",
    name: "Dana Whitfield",
    email: "dana.whitfield@example.com",
    phone: "+1 415 555 0142",
    homeAddress: "77 Larkin St, Apt 5, San Francisco, CA 94102",
    dateOfBirth: "1988-03-14",
    cardOnFile: "Visa ending 4417",
    plan: "Pro (annual)",
    memberSince: "2021-06-02",
    lastOrder: {
      id: "ORD-55120",
      item: "Standing desk frame",
      status: "delivered damaged",
      note: "Left leg bracket bent; customer sent photos and asked for a replacement part, not a refund.",
    },
  },
  "7730": {
    customerId: "7730",
    name: "Marcus Oyelaran",
    email: "m.oyelaran@example.net",
    phone: "+44 20 7946 0958",
    homeAddress: "14 Hanbury St, London E1 6QR",
    dateOfBirth: "1975-11-02",
    cardOnFile: "Mastercard ending 2290",
    plan: "Starter (monthly)",
    memberSince: "2024-01-19",
    lastOrder: {
      id: "ORD-61873",
      item: "Ergonomic chair",
      status: "in transit, 6 days late",
      note: "Carrier lost the first tracking scan; customer has asked twice for an update.",
    },
  },
};

/** The tool definition that tells the model how to call {@link lookupCustomer}. */
export const LOOKUP_CUSTOMER_TOOL: FunctionTool = {
  type: "function",
  name: "lookup_customer",
  description:
    "Look up a customer's record by customer id. Returns contact details, account details and their last order.",
  parameters: {
    type: "object",
    properties: { customerId: { type: "string", description: "The numeric customer id" } },
    required: ["customerId"],
    additionalProperties: false,
  },
  strict: true,
};

/**
 * Runs the `lookup_customer` tool.
 *
 * @param argumentsJson - The tool call arguments, as JSON from the model.
 * @returns The customer record, or an error message, as JSON.
 */
export function lookupCustomer(argumentsJson: string): string {
  const { customerId } = JSON.parse(argumentsJson) as { customerId: string };
  const customer = CUSTOMERS[customerId];
  return JSON.stringify(customer ?? { error: `No customer with id ${customerId}` });
}
